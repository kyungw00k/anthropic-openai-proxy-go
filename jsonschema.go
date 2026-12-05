package proxy

import (
	"bytes"
	"encoding/json"
	"strings"
)

// maxSchemaDepth caps how deep sanitizeInputSchema will recurse. Pydantic
// occasionally produces deeply nested schemas, but 100 levels is well past
// any realistic tool definition while still bounding worst-case work for
// pathological inputs.
const maxSchemaDepth = 100

// sanitizeInputSchema dereferences local $ref pointers and removes the
// $defs / definitions tables from a JSON Schema. Many OpenAI-compatible
// structured-output backends (vLLM grammar, Outlines, Ollama) reject
// schemas with unresolved $refs, so SDK-generated tool schemas (which
// commonly use $defs to describe nested models) fail to constrain
// generation. Inlining the refs lets those backends honor the schema.
//
// Behavior:
//   - $ref values shaped "#/$defs/Foo" or "#/definitions/Foo" are inlined.
//   - $ref values pointing elsewhere (external URLs, JSON-pointer subpaths,
//     anchors) are left intact.
//   - The top-level $defs and definitions keys are dropped after the pass.
//   - Circular references are detected by tracking the resolution stack;
//     the cycle is broken by leaving the offending $ref untouched.
//   - Recursion is capped at maxSchemaDepth.
//   - On any error (malformed JSON, etc.) the original schema is returned
//     unchanged so we never block a request because of sanitization.
//
// The transformation is a no-op when the schema has no $defs/definitions;
// that common path is a substring check with no parse.
func sanitizeInputSchema(raw json.RawMessage) json.RawMessage {
	// No defs table means nothing to inline; skip the parse entirely.
	if !bytes.Contains(raw, []byte(`"$defs"`)) && !bytes.Contains(raw, []byte(`"definitions"`)) {
		return raw
	}
	var root any
	if err := json.Unmarshal(raw, &root); err != nil {
		return raw
	}
	obj, ok := root.(map[string]any)
	if !ok {
		return raw
	}

	defs := map[string]any{}
	if d, ok := obj["$defs"].(map[string]any); ok {
		for k, v := range d {
			defs[k] = v
		}
	}
	if d, ok := obj["definitions"].(map[string]any); ok {
		for k, v := range d {
			defs[k] = v
		}
	}
	if len(defs) == 0 {
		return raw
	}

	var visit func(node any, depth int, stack map[string]bool) any
	visit = func(node any, depth int, stack map[string]bool) any {
		if depth > maxSchemaDepth {
			return node
		}
		switch v := node.(type) {
		case map[string]any:
			if ref, hasRef := v["$ref"].(string); hasRef {
				name := localRefName(ref)
				if name != "" {
					if stack[name] {
						// Circular — leave $ref intact so it's still
						// parseable, even if the backend will reject it.
						return v
					}
					def, found := defs[name]
					if !found {
						return v
					}
					stack[name] = true
					resolved := visit(deepCopyJSON(def), depth+1, stack)
					delete(stack, name)
					// Sibling fields next to $ref (e.g. description, title)
					// are valid in JSON Schema 2020-12 — merge them into
					// the resolved object, with the inlined def winning on
					// key collisions.
					if rm, ok := resolved.(map[string]any); ok {
						for k, val := range v {
							if k == "$ref" {
								continue
							}
							if _, exists := rm[k]; !exists {
								rm[k] = val
							}
						}
						return rm
					}
					return resolved
				}
				return v
			}
			for k, val := range v {
				v[k] = visit(val, depth+1, stack)
			}
			return v
		case []any:
			for i, val := range v {
				v[i] = visit(val, depth+1, stack)
			}
			return v
		}
		return node
	}

	for k, v := range obj {
		if k == "$defs" || k == "definitions" {
			continue
		}
		obj[k] = visit(v, 1, map[string]bool{})
	}
	delete(obj, "$defs")
	delete(obj, "definitions")

	out, err := json.Marshal(obj)
	if err != nil {
		return raw
	}
	return out
}

// localRefName extracts the def name from a JSON-pointer $ref of the form
// "#/$defs/<name>" or "#/definitions/<name>". Returns "" for any other
// shape so the caller leaves the $ref untouched.
func localRefName(ref string) string {
	const prefDefs = "#/$defs/"
	const prefDefn = "#/definitions/"
	switch {
	case strings.HasPrefix(ref, prefDefs):
		name := ref[len(prefDefs):]
		if name == "" || strings.ContainsAny(name, "/#") {
			return ""
		}
		return name
	case strings.HasPrefix(ref, prefDefn):
		name := ref[len(prefDefn):]
		if name == "" || strings.ContainsAny(name, "/#") {
			return ""
		}
		return name
	}
	return ""
}

// deepCopyJSON makes an independent copy of a JSON-decoded value via
// marshal/unmarshal. We need this because each $ref resolution should
// yield a distinct subtree (otherwise mutating one occurrence would
// affect others).
func deepCopyJSON(v any) any {
	raw, err := json.Marshal(v)
	if err != nil {
		return v
	}
	var out any
	if err := json.Unmarshal(raw, &out); err != nil {
		return v
	}
	return out
}
