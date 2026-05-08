package proxy

import (
	"encoding/json"
	"strings"
	"testing"
)

// helper: parse possibly compact JSON and re-marshal to a stable form for
// substring assertions.
func mustJSON(t *testing.T, raw json.RawMessage) map[string]any {
	t.Helper()
	var v map[string]any
	if err := json.Unmarshal(raw, &v); err != nil {
		t.Fatalf("unmarshal: %v\n%s", err, string(raw))
	}
	return v
}

func TestSanitizeInputSchema_Noop(t *testing.T) {
	cases := []json.RawMessage{
		nil,
		json.RawMessage(``),
		json.RawMessage(`{"type":"object","properties":{"x":{"type":"string"}}}`),
		json.RawMessage(`null`),
		json.RawMessage(`"not an object"`),
		json.RawMessage(`{not json`),
	}
	for i, c := range cases {
		got := sanitizeInputSchema(c)
		if string(got) != string(c) {
			t.Errorf("case %d: expected unchanged, got %q (was %q)", i, string(got), string(c))
		}
	}
}

func TestSanitizeInputSchema_DefsInlined(t *testing.T) {
	in := json.RawMessage(`{
		"type":"object",
		"properties":{
			"address":{"$ref":"#/$defs/Address"}
		},
		"$defs":{
			"Address":{"type":"object","properties":{"city":{"type":"string"}}}
		}
	}`)
	out := sanitizeInputSchema(in)
	obj := mustJSON(t, out)
	if _, has := obj["$defs"]; has {
		t.Errorf("$defs not stripped from output: %s", string(out))
	}
	props := obj["properties"].(map[string]any)
	addr := props["address"].(map[string]any)
	if addr["type"] != "object" {
		t.Errorf("$ref not inlined: %+v", addr)
	}
	if _, has := addr["$ref"]; has {
		t.Errorf("$ref still present after inline: %+v", addr)
	}
}

func TestSanitizeInputSchema_DefinitionsInlined(t *testing.T) {
	// Older draft-07 style uses "definitions" instead of "$defs".
	in := json.RawMessage(`{
		"type":"object",
		"properties":{"a":{"$ref":"#/definitions/A"}},
		"definitions":{"A":{"type":"integer"}}
	}`)
	out := sanitizeInputSchema(in)
	obj := mustJSON(t, out)
	if _, has := obj["definitions"]; has {
		t.Errorf("definitions not stripped: %s", string(out))
	}
	props := obj["properties"].(map[string]any)
	a := props["a"].(map[string]any)
	if a["type"] != "integer" {
		t.Errorf("definitions ref not inlined: %+v", a)
	}
}

func TestSanitizeInputSchema_NestedDefs(t *testing.T) {
	in := json.RawMessage(`{
		"type":"object",
		"properties":{"box":{"$ref":"#/$defs/Box"}},
		"$defs":{
			"Box":{"type":"object","properties":{"item":{"$ref":"#/$defs/Item"}}},
			"Item":{"type":"string","enum":["a","b"]}
		}
	}`)
	out := sanitizeInputSchema(in)
	obj := mustJSON(t, out)
	props := obj["properties"].(map[string]any)
	box := props["box"].(map[string]any)
	boxProps := box["properties"].(map[string]any)
	item := boxProps["item"].(map[string]any)
	if item["type"] != "string" {
		t.Errorf("nested ref not resolved: %+v", item)
	}
	enum, ok := item["enum"].([]any)
	if !ok || len(enum) != 2 {
		t.Errorf("nested ref enum lost: %+v", item)
	}
}

func TestSanitizeInputSchema_CircularRefLeftIntact(t *testing.T) {
	// Self-referential tree node: Node.children -> array of Node.
	in := json.RawMessage(`{
		"type":"object",
		"properties":{"root":{"$ref":"#/$defs/Node"}},
		"$defs":{
			"Node":{
				"type":"object",
				"properties":{
					"name":{"type":"string"},
					"children":{"type":"array","items":{"$ref":"#/$defs/Node"}}
				}
			}
		}
	}`)
	out := sanitizeInputSchema(in)
	if !strings.Contains(string(out), `"$ref"`) {
		t.Errorf("expected the inner self-ref to be preserved as $ref: %s", string(out))
	}
	// $defs must still be removed even when a cycle exists.
	if strings.Contains(string(out), `"$defs"`) {
		t.Errorf("$defs should have been stripped even with circular ref: %s", string(out))
	}
	// The outer ref must have been resolved at least once.
	obj := mustJSON(t, out)
	root := obj["properties"].(map[string]any)["root"].(map[string]any)
	if root["type"] != "object" {
		t.Errorf("outer ref not resolved before circular detection: %+v", root)
	}
}

func TestSanitizeInputSchema_MissingDefLeftIntact(t *testing.T) {
	in := json.RawMessage(`{
		"type":"object",
		"properties":{"x":{"$ref":"#/$defs/Missing"}},
		"$defs":{"Other":{"type":"string"}}
	}`)
	out := sanitizeInputSchema(in)
	if !strings.Contains(string(out), `"$ref":"#/$defs/Missing"`) {
		t.Errorf("dangling $ref should be left alone: %s", string(out))
	}
	if strings.Contains(string(out), `"Other"`) {
		t.Errorf("unused def should still be stripped: %s", string(out))
	}
}

func TestSanitizeInputSchema_ExternalRefLeftIntact(t *testing.T) {
	in := json.RawMessage(`{
		"type":"object",
		"properties":{"x":{"$ref":"https://example.com/schema.json#/Address"}},
		"$defs":{"Local":{"type":"string"}}
	}`)
	out := sanitizeInputSchema(in)
	if !strings.Contains(string(out), `https://example.com/schema.json`) {
		t.Errorf("external $ref should pass through: %s", string(out))
	}
}

func TestSanitizeInputSchema_SiblingFieldsMergedWithoutOverwrite(t *testing.T) {
	// A $ref alongside a "description": JSON Schema 2020-12 says siblings
	// are valid; our merge should preserve the def's own keys but bring in
	// non-conflicting siblings (e.g. description from the call site).
	in := json.RawMessage(`{
		"type":"object",
		"properties":{
			"a":{"$ref":"#/$defs/Thing","description":"call-site desc","title":"OuterTitle"}
		},
		"$defs":{
			"Thing":{"type":"string","title":"InnerTitle"}
		}
	}`)
	out := sanitizeInputSchema(in)
	obj := mustJSON(t, out)
	a := obj["properties"].(map[string]any)["a"].(map[string]any)
	if a["type"] != "string" {
		t.Errorf("ref body not inlined: %+v", a)
	}
	if a["description"] != "call-site desc" {
		t.Errorf("call-site description lost: %+v", a)
	}
	// Inner def's title wins over the sibling title.
	if a["title"] != "InnerTitle" {
		t.Errorf("inner title should win on collision: %+v", a)
	}
}

func TestSanitizeInputSchema_NoDefsIsExactPassthrough(t *testing.T) {
	in := json.RawMessage(`{"type":"object","properties":{"x":{"type":"string"}}}`)
	out := sanitizeInputSchema(in)
	if string(out) != string(in) {
		t.Errorf("schema without defs should pass through unchanged.\n in: %s\nout: %s", string(in), string(out))
	}
}

// Pathological depth: a non-circular but very deep chain. Should still
// terminate because of the depth cap; output should be valid JSON.
func TestSanitizeInputSchema_DepthCapTerminates(t *testing.T) {
	// Build {properties:{a:{$ref:#/$defs/D0}}, $defs:{D0:{...$ref:D1}, D1:{...D2}, ...}}
	// with a long linear chain.
	type def struct {
		name string
		body map[string]any
	}
	const N = 250
	defs := map[string]any{}
	for i := 0; i < N; i++ {
		next := map[string]any{"$ref": "#/$defs/D" + itoa(i+1)}
		defs["D"+itoa(i)] = map[string]any{
			"type":       "object",
			"properties": map[string]any{"next": next},
		}
	}
	defs["D"+itoa(N)] = map[string]any{"type": "string"}
	root := map[string]any{
		"type":       "object",
		"properties": map[string]any{"a": map[string]any{"$ref": "#/$defs/D0"}},
		"$defs":      defs,
	}
	raw, _ := json.Marshal(root)
	out := sanitizeInputSchema(raw)
	// Output must be valid JSON.
	var v any
	if err := json.Unmarshal(out, &v); err != nil {
		t.Fatalf("output is not valid JSON: %v", err)
	}
	// $defs must be stripped regardless of depth termination.
	if strings.Contains(string(out), `"$defs"`) {
		t.Errorf("$defs not stripped under depth cap: %s", string(out)[:200])
	}
}

// minimal stdlib-only int-to-string used for test fixtures, avoiding
// strconv at top-level to keep imports tight.
func itoa(i int) string {
	if i == 0 {
		return "0"
	}
	neg := false
	if i < 0 {
		neg, i = true, -i
	}
	var buf [20]byte
	pos := len(buf)
	for i > 0 {
		pos--
		buf[pos] = byte('0' + i%10)
		i /= 10
	}
	if neg {
		pos--
		buf[pos] = '-'
	}
	return string(buf[pos:])
}

// Smoke test through the public TranslateRequest path: a tool with
// $defs should emit OpenAI parameters with the def inlined.
func TestTranslateRequestInlinesToolSchemaDefs(t *testing.T) {
	body := &AnthropicRequest{
		Model:     "m",
		MaxTokens: 10,
		Messages:  []AnthropicMessage{{Role: "user", Content: json.RawMessage(`"hi"`)}},
		Tools: []AnthropicTool{{
			Name: "save",
			InputSchema: json.RawMessage(`{
				"type":"object",
				"properties":{"addr":{"$ref":"#/$defs/Addr"}},
				"$defs":{"Addr":{"type":"string"}}
			}`),
		}},
	}
	out, err := TranslateRequest(body, nil)
	if err != nil {
		t.Fatalf("translate: %v", err)
	}
	if len(out.Tools) != 1 {
		t.Fatalf("expected one tool, got %d", len(out.Tools))
	}
	params := string(out.Tools[0].Function.Parameters)
	if strings.Contains(params, `"$defs"`) {
		t.Errorf("$defs leaked into OAI tool parameters: %s", params)
	}
	if strings.Contains(params, `"$ref"`) {
		t.Errorf("$ref leaked into OAI tool parameters: %s", params)
	}
	if !strings.Contains(params, `"type":"string"`) {
		t.Errorf("inlined def body missing in OAI tool parameters: %s", params)
	}
}
