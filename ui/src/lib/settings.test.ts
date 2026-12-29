import assert from "node:assert/strict";
import { test } from "node:test";
import { customFields, DEFAULT_PREFS, parsePrefs } from "./prefs.ts";
import { parseExtra, SAMPLERS, serverSamplers } from "./samplers.ts";
import { readSettingsFile, settingsFile } from "./settings-file.ts";

const SAMPLING = {
  model: null as string | null,
  system: "",
  temperature: 0.7,
  maxTokens: null as number | null,
  samplers: "",
  extra: {},
};

test("a stored setting of the wrong kind is the default", () => {
  const prefs = parsePrefs({ sendOnEnter: "no", showStats: false, pasteAsFileChars: -5, other: 1 });
  assert.deepEqual(prefs, { ...DEFAULT_PREFS, showStats: false });
  assert.deepEqual(parsePrefs(null), DEFAULT_PREFS);
  assert.deepEqual(parsePrefs({ pdfDpi: 600, mcpSeconds: -1 }), DEFAULT_PREFS);
  assert.deepEqual(parsePrefs({ pdfDpi: 216, mcpSeconds: 0 }), { ...DEFAULT_PREFS, pdfDpi: 216, mcpSeconds: 0 });
});

test("custom fields are an object, and none of Studio's own", () => {
  assert.deepEqual(customFields(" "), { fields: {}, error: null });
  assert.deepEqual(customFields('{"seed": 1}'), { fields: { seed: 1 }, error: null });
  for (const bad of ["{", "[1]", "null", '{"messages": []}', '{"stream": false}'])
    assert.ok(customFields(bad).error, bad);
});

test("a sampler goes out under the server's name, in range, or not at all", () => {
  assert.deepEqual(
    parseExtra({ typical_p: 0.9, typ_p: 0.9, xtc_probability: 2, dry_base: "1", top_n_sigma: -1 }),
    { typical_p: 0.9, top_n_sigma: -1 },
  );
  // The two names llama-server spells differently are silently dropped here.
  const keys = SAMPLERS.map((sampler) => sampler.key);
  assert.ok(keys.includes("typical_p") && keys.includes("repetition_penalty"));
  assert.ok(!keys.includes("typ_p") && !keys.includes("repeat_penalty"));
});

test("the server's own values are read from its props", () => {
  const props = {
    default_generation_settings: { params: { repeat_penalty: 1.100000023841858, seed: 3 } },
  };
  assert.deepEqual(serverSamplers(props), { repetition_penalty: 1.1 });
  assert.deepEqual(serverSamplers(null), {});
});

test("a settings file comes back whole, without the model", () => {
  const prefs = { ...DEFAULT_PREFS, customCss: "a {}", sendOnEnter: false };
  const sampling = { ...SAMPLING, model: "m", system: "Be brief", maxTokens: 9, extra: { dry_base: 2 } };
  const file = settingsFile(prefs, sampling);
  assert.ok(!file.includes('"model"'));
  assert.deepEqual(readSettingsFile(file, SAMPLING), {
    prefs,
    sampling: { ...sampling, model: null },
  });
});

test("another file is refused, and a wrong value in ours is the default", () => {
  assert.throws(() => readSettingsFile("{", SAMPLING));
  assert.throws(() => readSettingsFile('{"prefs": {}}', SAMPLING));
  const file = { kind: "frink-studio-settings", sampling: { temperature: "hot", maxTokens: "9", extra: { nope: 1 }, model: "m" } };
  assert.deepEqual(readSettingsFile(JSON.stringify(file), SAMPLING).sampling, SAMPLING);
});
