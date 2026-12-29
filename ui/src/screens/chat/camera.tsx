import { useEffect, useRef, useState } from "react";
import * as Dialog from "@radix-ui/react-dialog";
import { useAui } from "@assistant-ui/react";
import { Camera } from "lucide-react";
import { Button } from "@/components/ui/button";

/** A phone's file picker has its camera in it already. */
const hasCamera = () =>
  !!navigator.mediaDevices?.getUserMedia && matchMedia("(pointer: fine)").matches;

/** Take a photo and add it to the message. */
export function CameraButton({ disabled, onClosed }: { disabled: boolean; onClosed: () => void }) {
  const [open, setOpen] = useState(false);
  if (!hasCamera()) return null;
  return (
    <Dialog.Root open={open} onOpenChange={setOpen}>
      <Dialog.Trigger asChild>
        <Button
          type="button"
          variant="ghost"
          size="icon"
          aria-label="Take a photo"
          title="Take a photo"
          disabled={disabled}
        >
          <Camera />
        </Button>
      </Dialog.Trigger>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-50 bg-black/70" />
        <Dialog.Content
          aria-describedby={undefined}
          onCloseAutoFocus={(event) => {
            event.preventDefault();
            onClosed();
          }}
          className="fixed top-1/2 left-1/2 z-50 w-[min(40rem,calc(100vw-2rem))] -translate-x-1/2 -translate-y-1/2 space-y-3 rounded-2xl border border-line bg-raised p-4 shadow-pop outline-none"
        >
          <Dialog.Title className="text-sm font-medium">Take a photo</Dialog.Title>
          <Viewfinder onDone={() => setOpen(false)} />
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}

/** Mounted only while the dialog is open, so the camera is on only then. */
function Viewfinder({ onDone }: { onDone: () => void }) {
  const aui = useAui();
  const video = useRef<HTMLVideoElement>(null);
  const [ready, setReady] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let stream: MediaStream | null = null;
    let live = true;
    const stop = () => stream?.getTracks().forEach((track) => track.stop());
    navigator.mediaDevices
      .getUserMedia({ video: { width: { ideal: 1920 } } })
      .then((opened) => {
        stream = opened;
        // Closed while the browser was still asking.
        if (!live) stop();
        else if (video.current) video.current.srcObject = opened;
      })
      .catch((cause: unknown) => {
        if (!live) return;
        const refused = cause instanceof Error && cause.name === "NotAllowedError";
        setError(
          refused
            ? "This page may not use the camera. The browser's site settings can allow it."
            : "No camera could be opened.",
        );
      });
    return () => {
      live = false;
      stop();
    };
  }, []);

  const take = () => {
    const from = video.current;
    if (!from) return;
    const canvas = document.createElement("canvas");
    canvas.width = from.videoWidth;
    canvas.height = from.videoHeight;
    canvas.getContext("2d")?.drawImage(from, 0, 0);
    canvas.toBlob((blob) => {
      if (!blob) return setError("The photo could not be taken.");
      // A photo that cannot be added has already said why, in the composer.
      aui.composer
        .addAttachment(new File([blob], "photo.jpg", { type: "image/jpeg" }))
        .catch(() => {})
        .finally(onDone);
    }, "image/jpeg", 0.92);
  };

  return (
    <>
      {error ? (
        <p role="alert" className="text-sm text-err">
          {error}
        </p>
      ) : (
        <video
          ref={video}
          autoPlay
          muted
          playsInline
          onLoadedMetadata={() => setReady(true)}
          className="aspect-video w-full rounded-xl bg-inset object-contain"
        />
      )}
      <div className="flex justify-end gap-2">
        <Dialog.Close asChild>
          <Button variant="ghost" size="sm">
            Cancel
          </Button>
        </Dialog.Close>
        <Button variant="primary" size="sm" disabled={!ready || !!error} onClick={take}>
          Take photo
        </Button>
      </div>
    </>
  );
}
