package proxy

import (
	"bufio"
	"bytes"
	"compress/gzip"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net/http"
	"strings"
	"sync"
	"time"
)

// Mode determines how the proxy handles incoming requests.
type Mode string

const (
	// ModeTranslate converts Anthropic Messages API requests to OpenAI Chat Completions format.
	ModeTranslate Mode = "translate"
	// ModePassthrough forwards Anthropic requests unchanged to an upstream Anthropic-compatible endpoint.
	ModePassthrough Mode = "passthrough"
)

// GzipRequestMode controls whether request bodies sent to the upstream are
// gzip-compressed (Content-Encoding: gzip).
//
// HTTP has no negotiation for request-body codings (Accept-Encoding covers
// responses only), and support varies by server: some OpenAI-compatible
// providers accept gzipped request bodies, while FastAPI/Starlette-based
// stacks (vLLM among them) do not decode them and fail with 400. Hence:
type GzipRequestMode int

const (
	// GzipRequestOff never compresses. Default; always safe.
	GzipRequestOff GzipRequestMode = iota
	// GzipRequestOn always compresses eligible bodies and surfaces upstream
	// errors as-is. For upstreams known to accept gzip.
	GzipRequestOn
	// GzipRequestAuto probes with a compressed request and, on a 400/415
	// rejection (which happens before the upstream runs the model, so a
	// retry is free of double billing), transparently retries uncompressed
	// once and caches the decision for the process lifetime.
	GzipRequestAuto
)

// gzipMinBodySize is the smallest request body considered worth compressing.
// Below this, gzip overhead exceeds the savings (see e.g. DeepInfra's
// request-compression guidance).
const gzipMinBodySize = 1024

type Server struct {
	gatewayURL string
	gatewayKey string
	mode       Mode
	client     *http.Client
	modelMap   map[string]string
	toolStream bool
	gzipMode   GzipRequestMode

	// gzipMu guards the auto-discovered request-compression decision.
	gzipMu     sync.Mutex
	gzipProbed bool
	gzipWorks  bool
}

// Option configures a Server.
type Option func(*Server)

// WithModelMap sets a custom model name mapping.
// When translating requests, model names are looked up in this map.
// If a model is not found, the original name is used as-is.
func WithModelMap(m map[string]string) Option {
	return func(s *Server) {
		s.modelMap = m
	}
}

// WithHTTPClient sets a custom HTTP client for upstream requests.
func WithHTTPClient(c *http.Client) Option {
	return func(s *Server) {
		s.client = c
	}
}

// WithRequestGzip controls upstream request-body compression. See
// GzipRequestMode for the modes; the default is GzipRequestOff.
func WithRequestGzip(mode GzipRequestMode) Option {
	return func(s *Server) {
		s.gzipMode = mode
	}
}

// gzipBody compresses body at BestSpeed (ratio within ~10% of default level
// at several times the throughput — the right trade for a latency-sensitive
// proxy hop). It returns nil when compression does not pay off, in which case
// the caller should send the original bytes.
func gzipBody(body []byte) []byte {
	if len(body) < gzipMinBodySize {
		return nil
	}
	var buf bytes.Buffer
	zw := gzip.NewWriter(&buf)
	if _, err := zw.Write(body); err != nil {
		return nil
	}
	if err := zw.Close(); err != nil {
		return nil
	}
	if buf.Len() >= len(body) {
		return nil
	}
	return buf.Bytes()
}

// gzipDecision returns whether the next upstream request should be sent
// compressed, and whether the outcome resolves the auto-probe (for caching).
func (s *Server) gzipDecision() (compress bool, probing bool) {
	switch s.gzipMode {
	case GzipRequestOn:
		return true, false
	case GzipRequestAuto:
		s.gzipMu.Lock()
		defer s.gzipMu.Unlock()
		if s.gzipProbed {
			return s.gzipWorks, false
		}
		return true, true
	default:
		return false, false
	}
}

// gunzipBody decodes a gzip-compressed request body.
func gunzipBody(body []byte) ([]byte, error) {
	zr, err := gzip.NewReader(bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	defer zr.Close() //nolint:errcheck
	return io.ReadAll(zr)
}

// cacheGzipOutcome records an auto-probe outcome.
func (s *Server) cacheGzipOutcome(works bool) {
	s.gzipMu.Lock()
	defer s.gzipMu.Unlock()
	s.gzipProbed = true
	s.gzipWorks = works
}

// WithToolStream enables GLM's `tool_stream` parameter on streaming requests
// that carry tools. When enabled (and the request is streaming with tools),
// the proxy sends `tool_stream: true` to the upstream so GLM-5.2 streams tool
// call arguments incrementally as standard OpenAI `delta.tool_calls` fragments
// instead of emitting them in a single shot. The streaming translator already
// accumulates those fragments, so this is purely a request-side toggle.
//
// Non-GLM OpenAI-compatible backends ignore the field; strict ones may reject
// the non-standard parameter, so this is opt-in and defaults to off.
func WithToolStream(enabled bool) Option {
	return func(s *Server) {
		s.toolStream = enabled
	}
}

// newHTTPClient builds the upstream HTTP client. The pool is sized for
// fan-out traffic (Claude Code runs parallel subagents that easily exceed
// Go's default MaxIdleConnsPerHost of 2); with too few idle slots the proxy
// closes healthy keep-alive connections and pays a fresh TCP+TLS handshake
// on the next request, which lands directly on TTFT. ForceAttemptHTTP2 is
// set explicitly so h2 multiplexing stays on even if a future change adds
// a custom TLSClientConfig (which would otherwise disable auto-negotiation).
func newHTTPClient() *http.Client {
	return &http.Client{
		Timeout: 0, // No timeout for streaming
		Transport: &http.Transport{
			MaxIdleConns:        256,
			MaxIdleConnsPerHost: 128,
			IdleConnTimeout:     90 * time.Second,
			ForceAttemptHTTP2:   true,
		},
	}
}

// NewServer creates a proxy Server that translates Anthropic requests to OpenAI format
// and forwards them to gatewayURL (should be an OpenAI-compatible /v1/chat/completions endpoint).
func NewServer(gatewayURL, gatewayKey string, opts ...Option) *Server {
	s := &Server{
		gatewayURL: gatewayURL,
		gatewayKey: gatewayKey,
		mode:       ModeTranslate,
		client:     newHTTPClient(),
	}
	for _, o := range opts {
		o(s)
	}
	return s
}

// NewPassthroughServer creates a proxy Server that forwards Anthropic requests unchanged
// to anthropicBaseURL. All Anthropic-specific headers (x-api-key, anthropic-version,
// anthropic-beta) are preserved and forwarded.
func NewPassthroughServer(anthropicBaseURL, authToken string, opts ...Option) *Server {
	s := &Server{
		gatewayURL: strings.TrimRight(anthropicBaseURL, "/") + "/v1/messages",
		gatewayKey: authToken,
		mode:       ModePassthrough,
		client:     newHTTPClient(),
	}
	for _, o := range opts {
		o(s)
	}
	return s
}

// Handler returns an http.Handler that serves the proxy endpoints.
//
// Routes:
//   - POST /v1/messages — proxy handler
//   - GET  /v1/models   — model list
//   - GET  /health      — health check
func (s *Server) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("/v1/messages/count_tokens", s.handleCountTokens)
	mux.HandleFunc("/v1/messages", s.handleMessages)
	mux.HandleFunc("/v1/models", s.handleModels)
	mux.HandleFunc("/health", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.Write([]byte(`{"status":"ok"}`)) //nolint:errcheck
	})
	return mux
}

// MapModel translates a model name using the configured mapping.
// If no mapping exists, the original name is returned as-is.
func (s *Server) MapModel(model string) string {
	if s.modelMap != nil {
		if mapped, ok := s.modelMap[model]; ok {
			return mapped
		}
	}
	return model
}

func (s *Server) handleMessages(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		s.sendError(w, http.StatusMethodNotAllowed, "Method not allowed")
		return
	}

	bodyBytes, err := io.ReadAll(r.Body)
	if err != nil {
		s.sendError(w, http.StatusBadRequest, "Failed to read request body")
		return
	}
	defer r.Body.Close()

	if s.mode == ModePassthrough {
		s.handlePassthrough(w, r, bodyBytes)
		return
	}

	// Translate mode decodes a gzipped request body here (some SDK clients
	// compress uploads); passthrough keeps the bytes and forwards the
	// Content-Encoding header unchanged instead.
	if r.Header.Get("Content-Encoding") == "gzip" {
		decrypted, gerr := gunzipBody(bodyBytes)
		if gerr != nil {
			s.sendError(w, http.StatusBadRequest, "Invalid gzip request body")
			return
		}
		bodyBytes = decrypted
	}

	var anthropicReq AnthropicRequest
	if err := json.Unmarshal(bodyBytes, &anthropicReq); err != nil {
		s.sendError(w, http.StatusBadRequest, "Invalid JSON")
		return
	}

	oaiReq, err := TranslateRequest(&anthropicReq, s.MapModel)
	if err != nil {
		s.sendError(w, http.StatusBadRequest, fmt.Sprintf("Translation error: %v", err))
		return
	}

	// GLM (and other backends honoring it) only streams tool-call parameters
	// as standard OpenAI delta.tool_calls fragments when `tool_stream` is set
	// alongside `stream`. Opt-in via WithToolStream; only meaningful for a
	// streaming request that actually carries tools.
	if s.toolStream && oaiReq.Stream && len(oaiReq.Tools) > 0 {
		ts := true
		oaiReq.ToolStream = &ts
	}

	oaiReqBytes, err := json.Marshal(oaiReq)
	if err != nil {
		s.sendError(w, http.StatusInternalServerError, "Failed to marshal request")
		return
	}

	// Request-body compression toward the upstream (optional; see
	// WithRequestGzip). The wire body and its Content-Encoding header are
	// chosen before dispatch; in auto mode a 400/415 rejection is retried
	// once uncompressed — safe because those statuses precede model
	// execution, so no double billing, and nothing has been written to the
	// client yet.
	wireBody := oaiReqBytes
	compress, probing := s.gzipDecision()
	if compress {
		if gz := gzipBody(oaiReqBytes); gz != nil {
			wireBody = gz
		} else {
			compress = false
		}
	}

	doUpstream := func(body []byte, gzipped bool) (*http.Response, error) {
		gatewayReq, err := http.NewRequestWithContext(r.Context(), "POST", s.gatewayURL, bytes.NewReader(body))
		if err != nil {
			return nil, err
		}
		gatewayReq.Header.Set("Content-Type", "application/json")
		if gzipped {
			gatewayReq.Header.Set("Content-Encoding", "gzip")
		}
		if s.gatewayKey != "" {
			gatewayReq.Header.Set("Authorization", "Bearer "+s.gatewayKey)
		}

		// Pass through auth from original request
		if auth := r.Header.Get("Authorization"); auth != "" && s.gatewayKey == "" {
			gatewayReq.Header.Set("Authorization", auth)
		}
		if apiKey := r.Header.Get("x-api-key"); apiKey != "" && s.gatewayKey == "" {
			gatewayReq.Header.Set("Authorization", "Bearer "+apiKey)
		}
		return s.client.Do(gatewayReq)
	}

	resp, err := doUpstream(wireBody, compress)
	if err != nil {
		log.Printf("[proxy] gateway error: %v", err)
		s.sendError(w, http.StatusBadGateway, fmt.Sprintf("Gateway error: %v", err))
		return
	}

	if probing && compress && (resp.StatusCode == http.StatusBadRequest || resp.StatusCode == http.StatusUnsupportedMediaType) {
		resp.Body.Close() //nolint:errcheck
		retried, rerr := doUpstream(oaiReqBytes, false)
		if rerr != nil {
			log.Printf("[proxy] gateway error (gzip fallback): %v", rerr)
			s.sendError(w, http.StatusBadGateway, fmt.Sprintf("Gateway error: %v", rerr))
			return
		}
		// The retry outcome settles the probe either way: success means the
		// rejection was about the encoding; another 400 conservatively
		// blames gzip too (restarts re-probe).
		s.cacheGzipOutcome(false)
		resp = retried
	} else if probing && compress && resp.StatusCode == http.StatusOK {
		s.cacheGzipOutcome(true)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		errBody, _ := io.ReadAll(resp.Body)
		log.Printf("[proxy] gateway %d: %s", resp.StatusCode, string(errBody))
		s.sendError(w, resp.StatusCode, string(errBody))
		return
	}

	if anthropicReq.Stream {
		s.handleStreaming(w, resp, anthropicReq.Model)
	} else {
		s.handleNonStreaming(w, resp, anthropicReq.Model)
	}
}

// handlePassthrough forwards the request body unchanged to the upstream Anthropic endpoint.
func (s *Server) handlePassthrough(w http.ResponseWriter, r *http.Request, bodyBytes []byte) {
	upstreamReq, err := http.NewRequestWithContext(r.Context(), "POST", s.gatewayURL, bytes.NewReader(bodyBytes))
	if err != nil {
		s.sendError(w, http.StatusInternalServerError, "Failed to create upstream request")
		return
	}

	upstreamReq.Header.Set("Content-Type", "application/json")

	// Forward auth: configured key takes priority, then original headers
	if s.gatewayKey != "" {
		upstreamReq.Header.Set("x-api-key", s.gatewayKey)
	} else {
		if apiKey := r.Header.Get("x-api-key"); apiKey != "" {
			upstreamReq.Header.Set("x-api-key", apiKey)
		}
		if auth := r.Header.Get("Authorization"); auth != "" {
			upstreamReq.Header.Set("Authorization", auth)
		}
	}

	// Forward Anthropic-specific headers unchanged
	for _, hdr := range []string{"anthropic-version", "anthropic-beta", "content-encoding"} {
		if v := r.Header.Get(hdr); v != "" {
			upstreamReq.Header.Set(hdr, v)
		}
	}

	resp, err := s.client.Do(upstreamReq)
	if err != nil {
		log.Printf("[proxy/passthrough] upstream error: %v", err)
		s.sendError(w, http.StatusBadGateway, fmt.Sprintf("Upstream error: %v", err))
		return
	}
	defer resp.Body.Close()

	// Copy upstream response headers to client
	for k, vals := range resp.Header {
		for _, v := range vals {
			w.Header().Add(k, v)
		}
	}
	w.WriteHeader(resp.StatusCode)

	if _, err := io.Copy(w, resp.Body); err != nil {
		log.Printf("[proxy/passthrough] copy error: %v", err)
	}

	if f, ok := w.(http.Flusher); ok {
		f.Flush()
	}
}

func (s *Server) handleNonStreaming(w http.ResponseWriter, resp *http.Response, requestModel string) {
	bodyBytes, err := io.ReadAll(resp.Body)
	if err != nil {
		s.sendError(w, http.StatusBadGateway, "Failed to read gateway response")
		return
	}

	var oaiResp OAIResponse
	if err := json.Unmarshal(bodyBytes, &oaiResp); err != nil {
		s.sendError(w, http.StatusBadGateway, "Failed to parse gateway response")
		return
	}

	anthropicResp := TranslateResponse(&oaiResp, requestModel)
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(anthropicResp) //nolint:errcheck
}

func (s *Server) handleStreaming(w http.ResponseWriter, resp *http.Response, requestModel string) {
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	w.WriteHeader(http.StatusOK)

	if f, ok := w.(http.Flusher); ok {
		f.Flush()
	}

	state := NewStreamState()
	reader := bufio.NewReader(resp.Body)

	flush := func() {
		if f, ok := w.(http.Flusher); ok {
			f.Flush()
		}
	}

	emitStreamError := func(msg string) {
		w.Write([]byte(SSE("error", StreamErrorEvent{ //nolint:errcheck
			Type: "error",
			Error: ErrorDetails{
				Type:    errorTypeForStatus(http.StatusBadGateway),
				Message: msg,
			},
		})))
		flush()
	}

	// SSE event-block accumulator. Per the SSE spec (whatwg HTML
	// EventSource), each event ends with a blank line and may contain
	// multiple `data:` field lines whose values are joined with "\n".
	// Most OpenAI-compatible backends emit one `data:` per event, but
	// Anthropic-compatible upstreams (passthrough mode) and any
	// spec-strict producer may split a single event across lines, so
	// we aggregate before dispatch (M6).
	var dataLines []string

	dispatchEvent := func() {
		if len(dataLines) == 0 {
			return
		}
		payload := "data: " + strings.Join(dataLines, "\n")
		dataLines = dataLines[:0]
		translated := TranslateStreamChunk(payload, requestModel, state)
		if translated != "" {
			w.Write([]byte(translated)) //nolint:errcheck
			flush()
		}
	}

	for {
		line, err := reader.ReadString('\n')
		hasLine := len(line) > 0
		if err != nil && err != io.EOF {
			log.Printf("[proxy] stream read error: %v", err)
			emitStreamError(fmt.Sprintf("upstream stream error: %v", err))
			break
		}

		if hasLine {
			// Strip the line terminator (handle both \n and \r\n).
			line = strings.TrimRight(line, "\n")
			line = strings.TrimRight(line, "\r")

			switch {
			case line == "":
				// Event boundary — dispatch the accumulated event.
				dispatchEvent()
			case strings.HasPrefix(line, ":"):
				// SSE comment, ignore.
			case strings.HasPrefix(line, "data:"):
				// Strip the field name and exactly one optional space.
				v := line[len("data:"):]
				v = strings.TrimPrefix(v, " ")
				dataLines = append(dataLines, v)
			default:
				// Other SSE fields (event:, id:, retry:) are not used
				// by the translator; ignore for now.
			}
		}

		if err == io.EOF {
			break
		}
	}

	// Flush any pending event that did not end with a blank line.
	dispatchEvent()

	// H5: Always flush close events on loop exit. If [DONE] already arrived,
	// this is a no-op (Flush is idempotent). If upstream closed without
	// sending [DONE] (vLLM abort, Ollama disconnect, network reset), this
	// guarantees the SDK client still sees a complete event sequence
	// (message_delta + message_stop). We only Flush when we managed to emit
	// at least one chunk (state.Started), to avoid synthesizing a bogus
	// close for a stream that never produced a message_start.
	if state.Started {
		if tail := state.Flush(); len(tail) > 0 {
			w.Write(tail) //nolint:errcheck
			flush()
		}
	}
}

func (s *Server) handleModels(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		s.sendError(w, http.StatusMethodNotAllowed, "Method not allowed")
		return
	}

	if s.mode == ModePassthrough {
		s.handleModelsPassthrough(w, r)
		return
	}

	s.handleModelsTranslate(w, r)
}

// handleModelsPassthrough forwards GET /v1/models to the upstream Anthropic endpoint.
func (s *Server) handleModelsPassthrough(w http.ResponseWriter, r *http.Request) {
	// gatewayURL is "baseURL/v1/messages", derive models URL
	modelsURL := strings.TrimSuffix(s.gatewayURL, "/v1/messages") + "/v1/models"

	upstreamReq, err := http.NewRequestWithContext(r.Context(), "GET", modelsURL, nil)
	if err != nil {
		s.sendError(w, http.StatusInternalServerError, "Failed to create upstream request")
		return
	}

	if s.gatewayKey != "" {
		upstreamReq.Header.Set("x-api-key", s.gatewayKey)
	} else if apiKey := r.Header.Get("x-api-key"); apiKey != "" {
		upstreamReq.Header.Set("x-api-key", apiKey)
	}
	if v := r.Header.Get("anthropic-version"); v != "" {
		upstreamReq.Header.Set("anthropic-version", v)
	}

	resp, err := s.client.Do(upstreamReq)
	if err != nil {
		s.sendError(w, http.StatusBadGateway, fmt.Sprintf("Upstream error: %v", err))
		return
	}
	defer resp.Body.Close()

	for k, vals := range resp.Header {
		for _, v := range vals {
			w.Header().Add(k, v)
		}
	}
	w.WriteHeader(resp.StatusCode)
	io.Copy(w, resp.Body) //nolint:errcheck
}

// handleModelsTranslate fetches models from the OpenAI-compatible gateway
// and translates the response to Anthropic format.
func (s *Server) handleModelsTranslate(w http.ResponseWriter, r *http.Request) {
	// gatewayURL may be ".../v1/chat/completions" or ".../v4/chat/completions" etc.
	// Strip "/chat/completions" and append "/models".
	modelsURL := strings.TrimSuffix(s.gatewayURL, "/chat/completions") + "/models"

	upstreamReq, err := http.NewRequestWithContext(r.Context(), "GET", modelsURL, nil)
	if err != nil {
		s.sendError(w, http.StatusInternalServerError, "Failed to create upstream request")
		return
	}

	if s.gatewayKey != "" {
		upstreamReq.Header.Set("Authorization", "Bearer "+s.gatewayKey)
	} else if auth := r.Header.Get("Authorization"); auth != "" {
		upstreamReq.Header.Set("Authorization", auth)
	} else if apiKey := r.Header.Get("x-api-key"); apiKey != "" {
		upstreamReq.Header.Set("Authorization", "Bearer "+apiKey)
	}

	resp, err := s.client.Do(upstreamReq)
	if err != nil {
		s.sendError(w, http.StatusBadGateway, fmt.Sprintf("Gateway error: %v", err))
		return
	}
	defer resp.Body.Close()

	bodyBytes, err := io.ReadAll(resp.Body)
	if err != nil {
		s.sendError(w, http.StatusBadGateway, "Failed to read gateway response")
		return
	}

	if resp.StatusCode != http.StatusOK {
		s.sendError(w, resp.StatusCode, string(bodyBytes))
		return
	}

	var oaiModels OAIModelList
	if err := json.Unmarshal(bodyBytes, &oaiModels); err != nil {
		s.sendError(w, http.StatusBadGateway, "Failed to parse models response")
		return
	}

	anthropicResp := TranslateModelList(&oaiModels)
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(anthropicResp) //nolint:errcheck
}

// handleCountTokens implements POST /v1/messages/count_tokens.
//
// In passthrough mode the request is forwarded unchanged. In translate mode
// the request is converted to OpenAI format and sent to the upstream
// `/tokenize` endpoint (vLLM convention); the response token count is
// repackaged into Anthropic's count_tokens shape.
func (s *Server) handleCountTokens(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		s.sendError(w, http.StatusMethodNotAllowed, "Method not allowed")
		return
	}

	bodyBytes, err := io.ReadAll(r.Body)
	if err != nil {
		s.sendError(w, http.StatusBadRequest, "Failed to read request body")
		return
	}
	defer r.Body.Close()

	if s.mode == ModePassthrough {
		s.passthroughTo(w, r, bodyBytes, "/v1/messages/count_tokens")
		return
	}

	if r.Header.Get("Content-Encoding") == "gzip" {
		decrypted, gerr := gunzipBody(bodyBytes)
		if gerr != nil {
			s.sendError(w, http.StatusBadRequest, "Invalid gzip request body")
			return
		}
		bodyBytes = decrypted
	}
	var req AnthropicCountTokensRequest
	if err := json.Unmarshal(bodyBytes, &req); err != nil {
		s.sendError(w, http.StatusBadRequest, "Invalid JSON")
		return
	}

	oaiReq := TranslateCountTokensRequest(&req, s.MapModel)
	oaiBytes, err := json.Marshal(oaiReq)
	if err != nil {
		s.sendError(w, http.StatusInternalServerError, "Failed to marshal request")
		return
	}

	tokenizeURL := strings.TrimSuffix(s.gatewayURL, "/chat/completions") + "/tokenize"
	upstreamReq, err := http.NewRequestWithContext(r.Context(), "POST", tokenizeURL, bytes.NewReader(oaiBytes))
	if err != nil {
		s.sendError(w, http.StatusInternalServerError, "Failed to create gateway request")
		return
	}
	upstreamReq.Header.Set("Content-Type", "application/json")
	s.applyOpenAIAuth(upstreamReq, r)

	resp, err := s.client.Do(upstreamReq)
	if err != nil {
		log.Printf("[proxy] tokenize gateway error: %v", err)
		s.sendError(w, http.StatusBadGateway, fmt.Sprintf("Gateway error: %v", err))
		return
	}
	defer resp.Body.Close()

	respBody, err := io.ReadAll(resp.Body)
	if err != nil {
		s.sendError(w, http.StatusBadGateway, "Failed to read gateway response")
		return
	}
	if resp.StatusCode != http.StatusOK {
		s.sendError(w, resp.StatusCode, string(respBody))
		return
	}

	// vLLM /tokenize returns: {"count": N, "max_model_len": M, "tokens": [...]}.
	// Some servers return {"count": N} or {"tokens": [...]}; tolerate either.
	var tokenizeResp struct {
		Count  int   `json:"count"`
		Tokens []int `json:"tokens"`
	}
	if err := json.Unmarshal(respBody, &tokenizeResp); err != nil {
		s.sendError(w, http.StatusBadGateway, "Failed to parse tokenize response")
		return
	}
	count := tokenizeResp.Count
	if count == 0 {
		count = len(tokenizeResp.Tokens)
	}

	w.Header().Set("Content-Type", "application/json")
	// Per spec the response is just `{"input_tokens": N}`. The optional
	// `context_management` field is a vLLM-specific extension and would
	// fail SDK validators; we omit it on the translate path.
	json.NewEncoder(w).Encode(AnthropicCountTokensResponse{ //nolint:errcheck
		InputTokens: count,
	})
}

// passthroughTo forwards bodyBytes to a fixed Anthropic path on the upstream
// (e.g., "/v1/messages/count_tokens"), preserving Anthropic auth headers.
func (s *Server) passthroughTo(w http.ResponseWriter, r *http.Request, bodyBytes []byte, path string) {
	baseURL := strings.TrimSuffix(s.gatewayURL, "/v1/messages")
	upstreamURL := baseURL + path

	upstreamReq, err := http.NewRequestWithContext(r.Context(), "POST", upstreamURL, bytes.NewReader(bodyBytes))
	if err != nil {
		s.sendError(w, http.StatusInternalServerError, "Failed to create upstream request")
		return
	}
	upstreamReq.Header.Set("Content-Type", "application/json")
	s.applyAnthropicAuth(upstreamReq, r)
	for _, hdr := range []string{"anthropic-version", "anthropic-beta", "content-encoding"} {
		if v := r.Header.Get(hdr); v != "" {
			upstreamReq.Header.Set(hdr, v)
		}
	}

	resp, err := s.client.Do(upstreamReq)
	if err != nil {
		s.sendError(w, http.StatusBadGateway, fmt.Sprintf("Upstream error: %v", err))
		return
	}
	defer resp.Body.Close()

	for k, vals := range resp.Header {
		for _, v := range vals {
			w.Header().Add(k, v)
		}
	}
	w.WriteHeader(resp.StatusCode)
	io.Copy(w, resp.Body) //nolint:errcheck
}

// applyOpenAIAuth sets Bearer auth on an upstream OpenAI-style request.
func (s *Server) applyOpenAIAuth(upstreamReq, r *http.Request) {
	if s.gatewayKey != "" {
		upstreamReq.Header.Set("Authorization", "Bearer "+s.gatewayKey)
		return
	}
	if auth := r.Header.Get("Authorization"); auth != "" {
		upstreamReq.Header.Set("Authorization", auth)
		return
	}
	if apiKey := r.Header.Get("x-api-key"); apiKey != "" {
		upstreamReq.Header.Set("Authorization", "Bearer "+apiKey)
	}
}

// applyAnthropicAuth sets x-api-key (or Authorization) on an upstream Anthropic-style request.
func (s *Server) applyAnthropicAuth(upstreamReq, r *http.Request) {
	if s.gatewayKey != "" {
		upstreamReq.Header.Set("x-api-key", s.gatewayKey)
		return
	}
	if apiKey := r.Header.Get("x-api-key"); apiKey != "" {
		upstreamReq.Header.Set("x-api-key", apiKey)
	}
	if auth := r.Header.Get("Authorization"); auth != "" {
		upstreamReq.Header.Set("Authorization", auth)
	}
}

func (s *Server) sendError(w http.ResponseWriter, statusCode int, message string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(statusCode)
	json.NewEncoder(w).Encode(NewError(statusCode, message)) //nolint:errcheck
}
