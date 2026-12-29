import { createContext } from "react";
import type { Attached } from "@/lib/attachments";

/** Every image of the open chat, in order, asked for when one is opened. */
export const GalleryContext = createContext<() => Attached[]>(() => []);
