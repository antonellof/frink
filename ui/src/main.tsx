import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import {
  createBrowserRouter,
  Navigate,
  RouterProvider,
} from "react-router";
import { AppShell } from "@/components/app-shell";
import { ChatScreen } from "@/screens/chat";
import { ModelsScreen } from "@/screens/models";
import { ActivityScreen } from "@/screens/activity";
import { ConnectScreen } from "@/screens/connect";
import { ExpertsScreen } from "@/screens/experts";
import { SessionsScreen } from "@/screens/sessions";
import { takeAgentSecret } from "@/lib/agent-secret";
import { agentsOffer } from "@/lib/agent-sessions";
import { connectAll } from "@/lib/mcp-servers";
import { watchPrefs } from "@/lib/prefs";
import { watchTheme } from "@/lib/theme";
import "@/index.css";

// Before the router reads the address, and at each link that is opened over
// this page: that only changes the fragment, and reloads nothing.
takeAgentSecret();
window.addEventListener("popstate", () => {
  if (takeAgentSecret()) void agentsOffer.look();
});

watchTheme();
watchPrefs();
connectAll();

// Where a browser allows it: on this computer, or over HTTPS.
if (import.meta.env.PROD && "serviceWorker" in navigator)
  navigator.serviceWorker.register("/sw.js").catch(() => {
    /* the page works without it, and cannot be installed */
  });

// `/` and `/ui` both land on Chat; `/ui/<screen>` deep links resolve
// directly. A static host answers every one of these paths with the same
// `index.html`, so a reload or a bookmark lands on the right screen
// instead of a 404.
//
// **The conversation is in the URL.** `/ui/chat` is a new chat and
// `/ui/chat/<id>` is that conversation, which is what makes the base URL
// a predictable entry point rather than "whatever was open last" — see
// `lib/entry-state.ts` for the whole rule. The optional segment is one
// route, not two, on purpose: two route objects would remount
// `ChatScreen` on every switch between a new chat and a saved one, and
// remounting it throws away the runtime holding the thread.
const router = createBrowserRouter([
  {
    path: "/",
    element: <AppShell />,
    children: [
      { index: true, element: <Navigate to="/ui/chat" replace /> },
      { path: "ui", element: <Navigate to="/ui/chat" replace /> },
      { path: "ui/chat/:conversationId?", element: <ChatScreen /> },
      { path: "ui/models", element: <ModelsScreen /> },
      { path: "ui/activity", element: <ActivityScreen /> },
      { path: "ui/connect", element: <ConnectScreen /> },
      { path: "ui/sessions/:sessionId?", element: <SessionsScreen /> },
      { path: "ui/experts", element: <ExpertsScreen /> },
      { path: "ui/settings", element: <Navigate to="/ui/chat#settings" replace /> },
      // Anything else the SPA fallback handed us is not a screen.
      { path: "*", element: <Navigate to="/ui/chat" replace /> },
    ],
  },
]);

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <RouterProvider router={router} />
  </StrictMode>,
);
