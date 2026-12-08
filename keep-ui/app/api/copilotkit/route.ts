import {
  CopilotRuntime,
  OpenAIAdapter,
  copilotRuntimeNextJSAppRouterEndpoint,
} from "@copilotkit/runtime";
import OpenAI, { OpenAIError } from "openai";
import { NextRequest } from "next/server";
import {
  initializeCopilotRuntime,
  resolveOpenAIConfig,
  selectWorkingBaseURL,
} from "./config";

export const POST = async (req: NextRequest) => {
  const resolvedConfig = resolveOpenAIConfig(process.env);
  let activeBaseURL = resolvedConfig.baseURL;
  if (resolvedConfig.apiKey && resolvedConfig.candidates.length > 1) {
    try {
      activeBaseURL = await selectWorkingBaseURL(resolvedConfig.candidates);
    } catch {
      activeBaseURL = resolvedConfig.baseURL;
    }
  }
  const orderedCandidates = [
    activeBaseURL,
    ...resolvedConfig.candidates.filter((url) => url !== activeBaseURL),
  ];

  const runtimeOptions = initializeCopilotRuntime(
    {
      ...resolvedConfig,
      baseURL: activeBaseURL,
      candidates: orderedCandidates,
    },
    {
      createOpenAI: (options) =>
        new OpenAI({
          apiKey: options.apiKey,
          organization: options.organization,
          baseURL: options.baseURL,
          timeout: options.timeout,
          maxRetries: options.maxRetries,
          fetch: options.fetch,
        }),
      createServiceAdapter: ({ openai, model }) =>
        new OpenAIAdapter({
          openai,
          ...(model ? { model } : {}),
        }),
      createRuntime: () => new CopilotRuntime(),
      onError: (error) => {
        if (error instanceof OpenAIError) {
          console.log("Error connecting to OpenAI", error.message);
        } else {
          console.error("Error initializing Copilot Runtime");
        }
      },
    }
  );

  if (
    !runtimeOptions ||
    !runtimeOptions.runtime ||
    !runtimeOptions.serviceAdapter
  ) {
    return new Response("Error initializing Copilot Runtime", { status: 500 });
  }
  const { handleRequest } = copilotRuntimeNextJSAppRouterEndpoint({
    runtime: runtimeOptions.runtime,
    serviceAdapter: runtimeOptions.serviceAdapter,
    endpoint: "/api/copilotkit",
  });

  return handleRequest(req);
};
