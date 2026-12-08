// @ts-nocheck
import test from "node:test";
import assert from "node:assert/strict";
import http from "node:http";

import {
  DEFAULT_COPILOTKIT_MODEL,
  DEFAULT_PRIMARY_BASE_URL,
  DEFAULT_STANDBY_BASE_URL,
  createFailoverFetch,
  initializeCopilotRuntime,
  resolveOpenAIConfig,
  selectWorkingBaseURL,
} from "./config.ts";

function startFakeServer(handler) {
  return new Promise((resolve) => {
    const server = http.createServer(handler);
    server.listen(0, "127.0.0.1", () => {
      const addr = server.address();
      resolve({
        baseURL: `http://127.0.0.1:${addr.port}/v1`,
        close: () => new Promise((done) => server.close(() => done())),
      });
    });
  });
}

test("resolveOpenAIConfig falls back to OPENAI_API_KEY, explicit baseURL, standby ladder, and cb-gemini-flash-high", () => {
  const cfg = resolveOpenAIConfig({
    OPENAI_API_KEY: "sk-9router-fallback-key",
    OPENAI_BASE_URL: "http://10.8.0.10:20128/v1/",
    NINEROUTER_STANDBY_BASE: "http://10.8.0.53:20129/v1/",
    OPENAI_MODEL_NAME: "cb-gemini-flash-high",
  });

  assert.equal(cfg.apiKey, "sk-9router-fallback-key");
  assert.equal(cfg.baseURL, "http://10.8.0.10:20128/v1");
  assert.deepEqual(cfg.candidates, [
    "http://10.8.0.10:20128/v1",
    "http://10.8.0.53:20129/v1",
  ]);
  assert.equal(cfg.model, "cb-gemini-flash-high");
  assert.ok(cfg.timeoutMs <= 30000);
});

test("resolveOpenAIConfig prefers OPEN_AI_API_KEY when set and uses default 9Router ladder", () => {
  const cfg = resolveOpenAIConfig({
    OPEN_AI_API_KEY: "sk-legacy-open-ai-key",
    OPENAI_API_KEY: "sk-secondary-key",
  });

  assert.equal(cfg.apiKey, "sk-legacy-open-ai-key");
  assert.deepEqual(cfg.candidates, [
    DEFAULT_PRIMARY_BASE_URL,
    DEFAULT_STANDBY_BASE_URL,
  ]);
  assert.equal(cfg.model, DEFAULT_COPILOTKIT_MODEL);
});

test("selectWorkingBaseURL fails over from unhealthy primary rung to healthy standby rung", async () => {
  const calls = [];
  const selected = await selectWorkingBaseURL(
    ["http://127.0.0.1:19991/v1", "http://127.0.0.1:19992/v1"],
    async (candidate) => {
      calls.push(candidate);
      return candidate.endsWith("19992/v1");
    }
  );

  assert.equal(selected, "http://127.0.0.1:19992/v1");
  assert.deepEqual(calls, [
    "http://127.0.0.1:19991/v1",
    "http://127.0.0.1:19992/v1",
  ]);
});

test("createFailoverFetch fails over HTTP 503 primary rung to loopback standby rung", async () => {
  let rung1Hits = 0;
  let rung2Hits = 0;

  const rung1 = await startFakeServer((req, res) => {
    rung1Hits += 1;
    res.writeHead(503, { "Content-Type": "application/json" });
    res.end(JSON.stringify({ error: "primary overloaded" }));
  });

  const rung2 = await startFakeServer((req, res) => {
    rung2Hits += 1;
    res.writeHead(200, { "Content-Type": "application/json" });
    res.end(
      JSON.stringify({
        id: "cmpl-standby",
        url: req.url,
        choices: [{ message: { role: "assistant", content: "standby-ok" } }],
      })
    );
  });

  try {
    const failoverFetch = createFailoverFetch(
      [rung1.baseURL, rung2.baseURL],
      fetch,
      5000
    );
    const resp = await failoverFetch(`${rung1.baseURL}/chat/completions`, {
      method: "POST",
      headers: {
        Authorization: "Bearer sk-secret-copilotkit-123456",
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ model: "cb-gemini-flash-high", messages: [] }),
    });

    assert.equal(resp.status, 200);
    const body = await resp.json();
    assert.equal(body.id, "cmpl-standby");
    assert.equal(body.url, "/v1/chat/completions");
    assert.equal(rung1Hits, 1);
    assert.equal(rung2Hits, 1);
  } finally {
    await rung1.close();
    await rung2.close();
  }
});

test("initializeCopilotRuntime wires OpenAI client with baseURL, model, and returns null when apiKey missing", () => {
  const missing = initializeCopilotRuntime(
    resolveOpenAIConfig({}),
    (opts) => ({ opts })
  );
  assert.equal(missing, null);

  let capturedClientOpts = null;
  let capturedAdapterArgs = null;
  const cfg = resolveOpenAIConfig({
    OPENAI_API_KEY: "sk-copilot-valid",
    OPENAI_BASE_URL: "http://10.8.0.10:20128/v1",
    NINEROUTER_STANDBY_BASE: "http://10.8.0.53:20129/v1",
    OPENAI_MODEL_NAME: "cb-gemini-flash-high",
  });

  const initialized = initializeCopilotRuntime(cfg, {
    createOpenAI: (opts) => {
      capturedClientOpts = opts;
      return { clientKind: "fake-openai", baseURL: opts.baseURL };
    },
    createServiceAdapter: ({ openai, model }) => {
      capturedAdapterArgs = { openai, model };
      return { adapterKind: "fake-adapter", model };
    },
    createRuntime: () => ({ runtimeKind: "fake-runtime" }),
  });

  assert.ok(initialized);
  assert.equal(capturedClientOpts.apiKey, "sk-copilot-valid");
  assert.equal(capturedClientOpts.baseURL, "http://10.8.0.10:20128/v1");
  assert.equal(capturedAdapterArgs.model, "cb-gemini-flash-high");
  assert.equal(initialized.runtime.runtimeKind, "fake-runtime");
  assert.equal(initialized.serviceAdapter.adapterKind, "fake-adapter");
});
