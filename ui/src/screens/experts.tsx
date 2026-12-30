import { useMemo } from "react";
import { Link, useOutletContext } from "react-router";
import { Grid3x3 } from "lucide-react";
import { Experts, WHAT_EXPERTS_ARE } from "@/components/experts/experts";
import { ExpertsPlaces } from "@/components/experts/places";
import { Page, PageHeader } from "@/components/page";
import { Button } from "@/components/ui/button";
import { EmptyState, Skeleton } from "@/components/ui/feedback";
import { begin } from "@/lib/experts";
import type { HealthState } from "@/lib/use-health";
import { useExpertsFeed, useExpertsOffer, useMedia } from "@/lib/use-experts";

/** The experts at work, with the whole window to themselves. */
export function ExpertsScreen() {
  const modelId = useOutletContext<HealthState>()?.health?.model?.id ?? null;
  const offer = useExpertsOffer(modelId);
  const wide = useMedia("(min-width: 56rem)");
  const { feed, state } = useExpertsFeed(offer.state === "ready", modelId);
  const still = useMemo(() => (offer.state === "none" && offer.view ? begin(offer.view, 0) : null), [offer]);
  return (
    <Page className="max-w-7xl">
      <PageHeader
        title="Experts at work"
        description={
          <p className="max-w-3xl">
            {offer.state === "ready" ? WHAT_EXPERTS_ARE : "What a mixture-of-experts model does while it answers."}
          </p>
        }
        actions={
          <Button asChild>
            <Link to="/ui/chat">Back to the chat</Link>
          </Button>
        }
      />
      {offer.state === "ready" ? (
        <Experts feed={feed} state={state} wide={wide} />
      ) : offer.state === "unknown" ? (
        <Skeleton className="h-64" />
      ) : (
        <>
          <EmptyState icon={Grid3x3} title={offer.why}>
            {offer.view ? "All of it works on every piece of text, so there is no choice to show." : null}
          </EmptyState>
          {still ? <ExpertsPlaces activity={still} at={0} wide={wide} /> : null}
        </>
      )}
    </Page>
  );
}
