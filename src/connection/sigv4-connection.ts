import { Connection } from "@opensearch-project/opensearch";
import type { ClientRequestArgs } from "node:http";
import { signAwsRequest, type AwsCredentials } from "./aws-sigv4.js";

/**
 * The client's `Connection` that signs every request with AWS SigV4 (agbossjs/opensearch#1), with no AWS SDK. The
 * credentials are fetched asynchronously by `OpenSearchConnection` before each request and held in `state`, because the
 * client builds a request synchronously.
 */

/** What the connection class signs with: the region, the service and the credentials of the request in flight. */
export interface SigV4State {
  readonly region: string;
  readonly service: "es" | "aoss";
  credentials: AwsCredentials | undefined;
  readonly now: () => Date;
}

type Built = ClientRequestArgs & {
  body?: string | Uint8Array | null;
  protocol: string;
  hostname: string;
};

/** The connection class for `state`. */
export function sigV4ConnectionClass(state: SigV4State): typeof Connection {
  return class SigV4Connection extends Connection {
    override buildRequestObject(params: unknown): ClientRequestArgs {
      const request = super.buildRequestObject(params) as Built;
      const { credentials } = state;
      if (credentials === undefined)
        throw new Error("no AWS credentials were fetched for this request");
      const port = request.port === undefined ? "" : `:${String(request.port)}`;
      const url = new URL(`${request.protocol}//${request.hostname}${port}${request.path ?? "/"}`);
      const headers: Record<string, string> = {};
      for (const [name, value] of Object.entries(request.headers ?? {}))
        if (value !== undefined) headers[name.toLowerCase()] = String(value);
      delete headers.authorization;
      const signed = signAwsRequest({
        method: request.method ?? "GET",
        url,
        headers,
        body: request.body ?? undefined,
        region: state.region,
        service: state.service,
        credentials,
        now: state.now(),
      });
      return { ...request, headers: signed };
    }
  };
}
