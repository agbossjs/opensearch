import { StoreClock, StoreTimeSource } from "@agboss/core";

/**
 * The host's time, for a script with no application clock (the CLI, a source built by hand): the core's own host clock
 * (`StoreTimeSource.Host`), the one place this package may name the wall time without a `Clock` of the application.
 */
const HOST = new StoreClock(StoreTimeSource.Host);

export const hostNow = (): Date => HOST.now();
