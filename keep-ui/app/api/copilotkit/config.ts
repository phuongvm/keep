export const DEFAULT_PRIMARY_BASE_URL = "http://10.8.0.10:20128/v1";
export const DEFAULT_STANDBY_BASE_URL = "http://10.8.0.53:20129/v1";
export const DEFAULT_COPILOTKIT_MODEL = "cb-gemini-flash-high";
export const DEFAULT_COPILOTKIT_TIMEOUT_MS = 30000;
export const DEFAULT_PROBE_TIMEOUT_MS = 3000;

export type EnvRecord = Record<string, string | undefined>;

export interface ResolvedOpenAIConfig {
  apiKey?: string;
  organization?: string;
  baseURL: string;
  candidates: string[];
  model: string;
  timeoutMs: number;
}

export interface CopilotOpenAIClientOptions {
  apiKey: string;
  organization?: string;
  baseURL: string;
  timeout: number;
  maxRetries: number;
  fetch: typeof fetch;
}

export interface CopilotRuntimeFactories<
  TClient = unknown,
  TAdapter = unknown,
  TRuntime = unknown,
> {
  createOpenAI: (options: CopilotOpenAIClientOptions) => TClient;
  createServiceAdapter?: (args: { openai: TClient; model: string }) => TAdapter;
  createRuntime?: () => TRuntime;
  onError?: (error: unknown) => void;
}

export interface InitializedCopilotRuntime<
  TClient = unknown,
  TAdapter = unknown,
  TRuntime = unknown,
> {
  openai: TClient;
  serviceAdapter: TAdapter | null;
  runtime: TRuntime | null;
  config: ResolvedOpenAIConfig;
}

function normalizeBaseURL(raw: string): string {
  return raw.trim().replace(/\/+$/, "");
}

function redactSecrets(message: string): string {
  return message
    .replace(/\b(Bearer\s+)[A-Za-z0-9._~+/=-]{8,}/gi, "$1<REDACTED>")
    .replace(/\b(?:sk|rk|pk|kp)-[A-Za-z0-9_-]{10,}\b/g, "<REDACTED>");
}

export function resolveOpenAIConfig(
  env: EnvRecord = process.env
): ResolvedOpenAIConfig {
  const apiKeyRaw = (env.OPEN_AI_API_KEY || env.OPENAI_API_KEY || "").trim();
  const orgRaw = (env.OPEN_AI_ORGANIZATION_ID || "").trim();
  const modelRaw = (env.OPENAI_MODEL_NAME || DEFAULT_COPILOTKIT_MODEL).trim();

  const rawCandidates: string[] = [];
  if (env.NINEROUTER_CANDIDATES && env.NINEROUTER_CANDIDATES.trim()) {
    for (const part of env.NINEROUTER_CANDIDATES.split(",")) {
      rawCandidates.push(part);
    }
  } else {
    const primary =
      env.OPENAI_BASE_URL || env.NINEROUTER_API_BASE || DEFAULT_PRIMARY_BASE_URL;
    const standby = env.NINEROUTER_STANDBY_BASE || DEFAULT_STANDBY_BASE_URL;
    rawCandidates.push(primary, standby);
  }

  const candidates: string[] = [];
  const seen: Record<string, boolean> = {};
  for (const item of rawCandidates) {
    const normalized = normalizeBaseURL(item);
    if (normalized && !seen[normalized]) {
      seen[normalized] = true;
      candidates.push(normalized);
    }
  }
  if (candidates.length === 0) {
    candidates.push(DEFAULT_PRIMARY_BASE_URL);
  }

  const parsedTimeout = Number(env.COPILOTKIT_OPENAI_TIMEOUT_MS);
  const timeoutMs =
    Number.isFinite(parsedTimeout) && parsedTimeout > 0
      ? Math.min(DEFAULT_COPILOTKIT_TIMEOUT_MS, Math.max(500, parsedTimeout))
      : DEFAULT_COPILOTKIT_TIMEOUT_MS;

  return {
    apiKey: apiKeyRaw || undefined,
    organization: orgRaw || undefined,
    baseURL: candidates[0],
    candidates,
    model: modelRaw || DEFAULT_COPILOTKIT_MODEL,
    timeoutMs,
  };
}

export async function defaultProbeBaseURL(
  baseURL: string,
  timeoutMs: number = DEFAULT_PROBE_TIMEOUT_MS
): Promise<boolean> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const response = await fetch(`${normalizeBaseURL(baseURL)}/models`, {
      method: "GET",
      signal: controller.signal,
    });
    return response.status < 500;
  } catch {
    return false;
  } finally {
    clearTimeout(timer);
  }
}

export async function selectWorkingBaseURL(
  candidates: string[],
  probeFn: (baseURL: string) => Promise<boolean> = defaultProbeBaseURL
): Promise<string> {
  if (!candidates || candidates.length === 0) {
    throw new Error("No 9Router candidate base URLs configured");
  }
  for (const candidate of candidates) {
    const normalized = normalizeBaseURL(candidate);
    if (!normalized) {
      continue;
    }
    try {
      const healthy = await probeFn(normalized);
      if (healthy) {
        return normalized;
      }
    } catch {
      // Advance to the next candidate rung.
    }
  }
  throw new Error("All 9Router candidate base URLs failed health probe");
}

function rewriteTargetForCandidate(
  inputUrl: string,
  candidates: string[],
  targetCandidate: string
): string {
  for (const candidate of candidates) {
    if (inputUrl.startsWith(candidate)) {
      const suffix = inputUrl.slice(candidate.length);
      return `${targetCandidate}${suffix}`;
    }
  }
  try {
    const parsed = new URL(inputUrl);
    const target = new URL(targetCandidate);
    const basePath = target.pathname.replace(/\/+$/, "");
    const suffixPath = parsed.pathname.replace(/^\/v1(?=\/|$)/, "");
    target.pathname = `${basePath}${suffixPath}`;
    target.search = parsed.search;
    return target.toString();
  } catch {
    return inputUrl;
  }
}

export function createFailoverFetch(
  candidates: string[],
  baseFetch: typeof fetch = fetch,
  timeoutMs: number = DEFAULT_COPILOTKIT_TIMEOUT_MS
): typeof fetch {
  const normalizedCandidates = candidates
    .map(normalizeBaseURL)
    .filter((item) => item.length > 0);
  const boundedTimeout = Math.min(
    DEFAULT_COPILOTKIT_TIMEOUT_MS,
    Math.max(500, timeoutMs)
  );

  return async (
    input: RequestInfo | URL,
    init?: RequestInit
  ): Promise<Response> => {
    const originalUrl =
      typeof input === "string"
        ? input
        : input instanceof URL
          ? input.toString()
          : input.url;

    if (normalizedCandidates.length === 0) {
      return baseFetch(input, init);
    }

    let lastError: unknown = null;
    let lastResponse: Response | null = null;

    for (let idx = 0; idx < normalizedCandidates.length; idx += 1) {
      const candidate = normalizedCandidates[idx];
      const targetUrl = rewriteTargetForCandidate(
        originalUrl,
        normalizedCandidates,
        candidate
      );
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), boundedTimeout);
      try {
        const response = await baseFetch(targetUrl, {
          ...init,
          signal: init?.signal || controller.signal,
        });
        if (response.status >= 500 && idx < normalizedCandidates.length - 1) {
          lastResponse = response;
          continue;
        }
        return response;
      } catch (err) {
        lastError = err;
      } finally {
        clearTimeout(timer);
      }
    }

    if (lastResponse) {
      return lastResponse;
    }
    const reason =
      lastError instanceof Error
        ? redactSecrets(lastError.message)
        : "upstream unreachable";
    throw new Error(`All 9Router candidate rungs failed: ${reason}`);
  };
}

export function initializeCopilotRuntime<
  TClient = unknown,
  TAdapter = unknown,
  TRuntime = unknown,
>(
  config: ResolvedOpenAIConfig,
  factoryOrFactories:
    | ((options: CopilotOpenAIClientOptions) => TClient)
    | CopilotRuntimeFactories<TClient, TAdapter, TRuntime>
): InitializedCopilotRuntime<TClient, TAdapter, TRuntime> | null {
  if (!config.apiKey) {
    return null;
  }

  const factories: CopilotRuntimeFactories<TClient, TAdapter, TRuntime> =
    typeof factoryOrFactories === "function"
      ? { createOpenAI: factoryOrFactories }
      : factoryOrFactories;

  try {
    const failoverFetch = createFailoverFetch(
      config.candidates,
      fetch,
      config.timeoutMs
    );
    const openai = factories.createOpenAI({
      apiKey: config.apiKey,
      organization: config.organization,
      baseURL: config.baseURL,
      timeout: config.timeoutMs,
      maxRetries: 0,
      fetch: failoverFetch,
    });
    const serviceAdapter = factories.createServiceAdapter
      ? factories.createServiceAdapter({ openai, model: config.model })
      : null;
    const runtime = factories.createRuntime ? factories.createRuntime() : null;
    return {
      openai,
      serviceAdapter,
      runtime,
      config,
    };
  } catch (error) {
    if (factories.onError) {
      factories.onError(error);
    }
    return null;
  }
}
