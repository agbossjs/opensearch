import { Clock } from "@agboss/core";
import type { Milliseconds } from "@agboss/core/units";

/** The wall clock for a test (`now` may be fixed): `sleep` is a real timer that ends at once when its signal aborts. */
export class RealClock extends Clock {
  constructor(private readonly fixed?: Date) {
    super();
  }

  now(): Date {
    return this.fixed ?? new Date();
  }

  sleep(delay: Milliseconds, signal?: AbortSignal): Promise<void> {
    return new Promise((resolve) => {
      const timer = setTimeout(resolve, delay);
      signal?.addEventListener(
        "abort",
        () => {
          clearTimeout(timer);
          resolve();
        },
        { once: true },
      );
    });
  }
}
