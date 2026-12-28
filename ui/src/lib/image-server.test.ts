// The image server: what is sent to it, and what is believed of its
// answer.

import assert from "node:assert/strict";
import { afterEach, test } from "node:test";

import {
  asksForImage,
  generateImage,
  imageBase,
  imageCommand,
  imageServerInfo,
  imageDataUrl,
  parseImageRequest,
} from "./image-server.ts";

const realFetch = globalThis.fetch;
afterEach(() => {
  globalThis.fetch = realFetch;
});
const server = { base: "http://127.0.0.1:8391", key: "", model: "" };
const answer = (status: number, body: unknown) => {
  const calls: { url: string; init: RequestInit }[] = [];
  globalThis.fetch = (async (url: string, init: RequestInit) => {
    calls.push({ url, init });
    return new Response(typeof body === "string" ? body : JSON.stringify(body), { status });
  }) as typeof fetch;
  return calls;
};

test("an address is reduced to the part before /v1", () => {
  assert.equal(imageBase(" http://127.0.0.1:8391/v1/ "), "http://127.0.0.1:8391");
  assert.equal(imageBase("https://host/images"), "https://host/images");
  assert.equal(imageBase(""), "");
  for (const bad of ["127.0.0.1:8391", "javascript:alert(1)", "http://u:p@host", "http://h/?k=1"])
    assert.equal(imageBase(bad), null, bad);
});

test("a request asks for one inline image, with its own key only", async () => {
  const calls = answer(200, { data: [{ b64_json: "iVBORw0KGgo=" }] });
  assert.equal(
    await generateImage({ ...server, key: "k", model: "sd" }, "an apple", { size: "512x512" }),
    "data:image/png;base64,iVBORw0KGgo=",
  );
  assert.equal(calls[0]?.url, "http://127.0.0.1:8391/v1/images/generations");
  assert.deepEqual(JSON.parse(String(calls[0]?.init.body)), {
    model: "sd",
    prompt: "an apple",
    n: 1,
    size: "512x512",
    response_format: "b64_json",
  });
  assert.equal((calls[0]?.init.headers as Record<string, string>).Authorization, "Bearer k");
  answer(200, { data: [{ b64_json: "/9j/4AAQ" }] });
  assert.match(await generateImage(server, "x", { size: "512x512" }), /^data:image\/jpeg/);
});

test("every way of failing says which", async () => {
  const fails = (status: number, body: unknown) => {
    answer(status, body);
    return generateImage(server, "x", { size: "512x512" }).then(
      () => "no error",
      (e: Error) => e.message,
    );
  };
  assert.match(await fails(400, { error: { message: "bad size" } }), /400: bad size/);
  assert.match(await fails(500, "boom"), /500: boom/);
  assert.match(await fails(200, { data: [{ url: "http://x/y.png" }] }), /link instead/);
  assert.match(await fails(200, { data: [{ b64_json: "PHNjcmlwdD4=" }] }), /holds no/);
  assert.match(await fails(200, null), /holds no/);
  globalThis.fetch = (async () => {
    throw new TypeError("Failed to fetch");
  }) as typeof fetch;
  await assert.rejects(generateImage(server, "x", { size: "512x512" }), /could not be reached.*cors-origins/s);
});

test("bytes that are no image, and sizes nobody offered, are refused", () => {
  assert.equal(imageDataUrl("iVBORw0K<b>"), null);
  assert.equal(imageDataUrl("R0lGOD"), null);
  assert.deepEqual(parseImageRequest({ size: "768x768" }), { size: "768x768" });
  assert.equal(parseImageRequest({ size: "9x9" }), null);
  assert.equal(parseImageRequest(undefined), null);
});

test("a request for a picture is recognised, and ordinary questions are not", () => {
  for (const yes of [
    "generate a tree image",
    "Create an image of a red fox",
    "can you draw a cat?",
    "please make me a small logo",
    "genera un'immagine di un albero",
    "disegna un gatto",
  ])
    assert.equal(asksForImage(yes), true, yes);
  // An image further in is what the request is about, not what it asks for.
  for (const no of [
    "What is in this image?",
    "Create a function that resizes an image",
    "How do I generate an image with Python?",
    "Make this email shorter",
    "The drawer is stuck",
    "",
  ])
    assert.equal(asksForImage(no), false, no);
});

test("/image takes the rest of the line as the prompt", () => {
  assert.equal(imageCommand("/image a tree"), "a tree");
  assert.equal(imageCommand("/image "), "");
  assert.equal(imageCommand("/image"), null);
  assert.equal(imageCommand("/images of trees"), null);
  assert.equal(imageCommand("what does /image do"), null);
  assert.equal(asksForImage("/image"), true);
});

test("space between /image and the prompt is not part of it", () => {
  assert.equal(imageCommand("/image   a boat "), "a boat ");
  assert.equal(imageCommand("/images of boats"), null);
});

test("work is asked for in the terms the server reads", async () => {
  const capabilities = (custom_sigmas: number[] | null) => ({
    defaults: { sample_params: { custom_sigmas } },
  });
  let port = 9000;
  // What reaches a server that describes itself like this.
  const sent = async (described: unknown, request: object) => {
    const bodies: Record<string, unknown>[] = [];
    globalThis.fetch = (async (url: string, init?: RequestInit) => {
      if (url.endsWith("/capabilities"))
        return new Response(JSON.stringify(described), { status: described ? 200 : 404 });
      if (!url.endsWith("/generations")) return new Response("", { status: 404 });
      bodies.push(JSON.parse(String(init?.body)));
      return new Response(JSON.stringify({ data: [{ b64_json: "iVBORw0KGgo=" }] }));
    }) as typeof fetch;
    const one = { ...server, base: `http://127.0.0.1:${++port}` };
    await generateImage(one, "a boat", { size: "512x512", ...request });
    return { control: (await imageServerInfo(one)).control, body: bodies[0]! };
  };
  const both = { steps: 30, quality: "high" };

  const sdcpp = await sent(capabilities(null), both);
  assert.equal(sdcpp.control, "steps");
  assert.equal(
    sdcpp.body.prompt,
    'a boat <sd_cpp_extra_args>{"sample_params":{"sample_steps":30}}</sd_cpp_extra_args>',
  );
  assert.equal("quality" in sdcpp.body, false);

  const other = await sent(null, both);
  assert.equal(other.control, "quality");
  assert.equal(other.body.prompt, "a boat");
  assert.equal(other.body.quality, "high");

  // A fixed schedule leaves nothing to choose.
  const turbo = await sent(capabilities([1, 0.5, 0]), both);
  assert.equal(turbo.control, "none");
  assert.equal(turbo.body.prompt, "a boat");
  assert.equal("quality" in turbo.body, false);

  assert.equal((await sent(capabilities(null), {})).body.prompt, "a boat");
});

test("stored image settings are checked one by one", () => {
  assert.deepEqual(parseImageRequest({ size: "1536x1024", steps: 30, quality: "low" }), {
    size: "1536x1024",
    steps: 30,
    quality: "low",
  });
  assert.deepEqual(parseImageRequest({ size: "512x512", steps: 9999, quality: "x" }), {
    size: "512x512",
  });
});

test("a server's model is called by its file, its list, or its address", async () => {
  const name = async (replies: Record<string, unknown>, model = "") => {
    globalThis.fetch = (async (url: string) => {
      const reply = replies[new URL(url).pathname];
      return new Response(JSON.stringify(reply ?? {}), { status: reply ? 200 : 404 });
    }) as typeof fetch;
    return (await imageServerInfo({ ...server, model })).model;
  };
  const described = { "/sdcpp/v1/capabilities": { model: { stem: "qwen_image" } } };
  const listed = { "/v1/models": { data: [{ id: "gpt-image" }] } };
  assert.equal(await name({ ...described, ...listed }), "qwen_image");
  assert.equal(await name(listed), "gpt-image");
  assert.equal(await name({}), "127.0.0.1:8391");
  assert.equal(await name(described, "chosen"), "chosen");
});
