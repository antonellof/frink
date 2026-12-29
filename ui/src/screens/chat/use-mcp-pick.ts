import { useEffect, useRef, useState } from "react";
import { useAui } from "@assistant-ui/react";
import { within, fillTemplate, type McpContent, type McpPrompt, type McpResource } from "@/lib/mcp";
import { cutText, plainName, toFiles } from "@/lib/mcp-files";
import type { Offer } from "@/lib/mcp-servers";
import { prefs } from "@/lib/prefs";
import type { Asked } from "@/screens/chat/mcp-form";

type State = { busy?: string; error?: string; note?: string };

/**
 * Gets what the reader picked from a server and puts it in the message box:
 * a prompt's words as text, a resource as a file. Nothing is asked of a
 * server before the pick, and nothing is sent to the model by it.
 */
export function useMcpPick(chat: string | null) {
  const aui = useAui();
  const [state, setState] = useState<State>({});
  const [asked, setAsked] = useState<Asked | null>(null);
  const going = useRef<AbortController | null>(null);

  // It was picked for the message of the chat that was on the screen.
  useEffect(
    () => () => {
      going.current?.abort();
      setState({});
    },
    [chat],
  );

  /** One at a time: another pick takes the place of the one before. */
  const get = async <T,>(what: string, ask: (signal: AbortSignal) => Promise<T>, put: (got: T) => Promise<string | undefined>) => {
    going.current?.abort();
    const mine = (going.current = new AbortController());
    setState({ busy: what });
    try {
      const got = await within(prefs().mcpSeconds, mine.signal, ask);
      if (mine.signal.aborted) return;
      const note = await put(got);
      if (going.current === mine) setState({ note });
    } catch (cause) {
      if (going.current !== mine) return;
      const why = cause instanceof Error ? cause.message : String(cause);
      setState(mine.signal.aborted ? {} : { error: `${what}: ${why}` });
    }
  };

  /** Adds what was read, and says what was left out. */
  const attach = async (contents: readonly McpContent[], server: string, name?: string) => {
    const { files, note } = toFiles(contents, server, name);
    // One that a message cannot hold has said why, over the box.
    for (const file of files) await aui.composer.addAttachment(file).catch(() => {});
    return note;
  };

  const prompt = ({ server, client }: Offer<McpPrompt>, item: McpPrompt) => {
    const title = plainName(item.title ?? item.name);
    const run = (values: Record<string, string>) =>
      void get(
        title,
        (signal) => client.prompt(item.name, values, { signal }),
        async ({ text, contents }) => {
          if (!text && !contents.length) throw new Error("the server sent nothing.");
          const before = aui.composer.getState().text.trimEnd();
          if (text) aui.composer.setText([before, cutText(text)].filter(Boolean).join("\n\n"));
          return attach(contents, server.name);
        },
      );
    if (!item.arguments.length) return run({});
    setAsked({ title, server: server.name, about: item.description, fields: item.arguments, onDone: run });
  };

  /** `onStart` is when it is certain: a form can still be closed. */
  const resource = ({ server, client }: Offer<McpResource>, item: McpResource, onStart?: () => void) => {
    const title = plainName(item.title ?? item.name);
    const run = (values: Record<string, string>) => {
      onStart?.();
      const uri = item.fields.length ? fillTemplate(item.uri, values) : item.uri;
      void get(
        title,
        (signal) => client.read(uri, { signal }),
        async (contents) => {
          if (!contents.length) throw new Error("the server sent nothing.");
          // What a template read goes by its own address.
          return attach(contents, server.name, item.fields.length ? undefined : item.name);
        },
      );
    };
    if (!item.fields.length) return run({});
    const fields = item.fields.map((name) => ({ name, required: true }));
    setAsked({ title, server: server.name, about: item.description, fields, onDone: run });
  };

  return {
    ...state,
    asked,
    closeForm: () => setAsked(null),
    stop: () => going.current?.abort(),
    prompt,
    resource,
  };
}
