import { useEffect, useRef } from "react";
import { useAui, useAuiState } from "@assistant-ui/react";
import { postJson, routes } from "@/lib/api";
import { cleanTitle, isFirstLine, titleRequest } from "@/lib/chat-title";
import { updateConversation } from "@/lib/conversations";
import { prefs } from "@/lib/prefs";
import { thinkLevels, type ThinkGears } from "@/lib/think-gears";
import { partsText } from "@/screens/chat/runtime";

type Answer = { choices?: { message?: { content?: string | null } }[] };

/** Asks the model to name a chat after its first exchange, when that is
 * chosen in Settings. The server's own title stands until then, and after
 * a failure. */
export function useModelTitle(
  chat: { id: string; title: string | null } | null,
  modelId: string | null,
  gears: ThinkGears | null,
) {
  const aui = useAui();
  const isRunning = useAuiState((s) => s.thread.isRunning);
  const count = useAuiState((s) => s.thread.messages.length);
  /** The first message of a chat that was started here. */
  const started = useRef<string | null>(null);

  useEffect(() => {
    const messages = aui.thread.getState().messages;
    if (isRunning) {
      if (count === 2) started.current = messages[0].id;
      return;
    }
    // The chat has no id until it is saved, a moment after the answer.
    // The next question may have been asked by then.
    if (count < 2 || !chat || !modelId || started.current !== messages[0].id) return;
    started.current = null;
    if (!prefs().modelTitles || messages[1].status?.type !== "complete") return;
    const [question, answer] = messages.map((message) => partsText(message.content).text.trim());
    if (!question || !answer || !isFirstLine(chat.title, question)) return;
    postJson<Answer>(routes.chatCompletions, {
      model: modelId,
      messages: [{ role: "user", content: titleRequest(question, answer, prefs().titlePrompt) }],
      temperature: 0,
      max_tokens: 400,
      // As little thinking as the model has: the one after the default.
      ...(gears ? thinkLevels(gears)[1].wire : {}),
    })
      .then((reply) => {
        const title = cleanTitle(reply.choices?.[0]?.message?.content ?? "");
        return title ? updateConversation(chat.id, { title }) : null;
      })
      .catch(() => {
        /* the first line is still its title */
      });
  }, [aui, isRunning, count, chat, modelId, gears]);
}
