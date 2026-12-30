// Keeps a press meant for something else from answering a question: one is
// taken only by a button that has stood where it is for a while.

export const SETTLE_MS = 500;

export class PressGuard {
  private place: string | null = null;
  private since = 0;
  private asked = 0;

  /** Whether what stands at `place` had been there long enough when a press
   * was `made`, which is before the page hears of it. `null` is nowhere. To
   * be asked often: a move is seen only when it is looked for, and a page
   * that stood still for a while may not have drawn what it has. */
  settled(place: string | null, now: number, made = now): boolean {
    if (place !== this.place || now - this.asked > SETTLE_MS) {
      this.place = place;
      this.since = now;
    }
    this.asked = now;
    return place !== null && made - this.since >= SETTLE_MS;
  }

  /** As if it had just come up. */
  restart() {
    this.place = null;
  }
}
