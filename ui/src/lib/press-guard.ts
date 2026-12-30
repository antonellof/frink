// Keeps a press meant for something else from answering a question: one is
// taken only by a button that has stood where it is for a while.

export const SETTLE_MS = 500;

export class PressGuard {
  private place: string | null = null;
  private since = 0;

  /** Whether what stands at `place` has been there long enough. `null` is
   * nowhere. To be asked often: a move is seen only when it is looked for. */
  settled(place: string | null, now: number): boolean {
    if (place !== this.place) {
      this.place = place;
      this.since = now;
    }
    return place !== null && now - this.since >= SETTLE_MS;
  }

  /** As if it had just come up. */
  restart() {
    this.place = null;
  }
}
