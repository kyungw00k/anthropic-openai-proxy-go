package proxy

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestErrorTypeForStatus(t *testing.T) {
	cases := []struct {
		code int
		want string
	}{
		{400, "invalid_request_error"},
		{401, "authentication_error"},
		{403, "permission_error"},
		{404, "not_found_error"},
		{429, "rate_limit_error"},
		{503, "overloaded_error"},
		{529, "overloaded_error"},
		{500, "api_error"},
		{502, "api_error"},
	}
	for _, c := range cases {
		if got := errorTypeForStatus(c.code); got != c.want {
			t.Errorf("status %d: got %q, want %q", c.code, got, c.want)
		}
	}
}

func TestNewErrorIncludesRequestID(t *testing.T) {
	e := NewError(http.StatusBadRequest, "bad")
	if e.Type != "error" || e.Error.Type != "invalid_request_error" {
		t.Errorf("unexpected error: %+v", e)
	}
	if !strings.HasPrefix(e.RequestID, "req_") || len(e.RequestID) < 8 {
		t.Errorf("request_id missing or too short: %q", e.RequestID)
	}
}

func TestSendErrorMapsStatusCode(t *testing.T) {
	srv := NewServer("http://localhost", "")
	rr := httptest.NewRecorder()
	srv.sendError(rr, http.StatusNotFound, "no such model")

	var got ErrorResponse
	if err := json.NewDecoder(rr.Body).Decode(&got); err != nil {
		t.Fatalf("decode: %v", err)
	}
	if got.Error.Type != "not_found_error" {
		t.Errorf("expected not_found_error, got %q", got.Error.Type)
	}
	if got.RequestID == "" {
		t.Error("request_id missing")
	}
}
