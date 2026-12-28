# Experimental asynchronous SPK3 checks

An invited contributor can start a paired v1.7 task before the other seat is filled.
A second contributor repeats the **whole** task, either concurrently or later.
This can reduce initial waiting. It still costs two training runs per accepted pair.
There is no partial audit or speculative application.

## Run a private trial

1. Deploy the coordinator with the default `CROWDGPT_ASYNC_PEER_MODE=off`.
   Confirm that ordinary clients can still train. Use an isolated coordinator, database,
   checkpoints and test accounts for trials.
2. Install a PyTorch client that supports `spk3-peer-v1` on each participating device.
   Sign in and enable **Settings → Training → Async peer checks** or set
   `CROWDGPT_ASYNC_PEER=1` in the client's environment. A verifier needs a measured
   throughput for the assigned precision. Use at least three eligible accounts on
   separate networks to exercise disputes.
3. Set these **server** variables before starting the trial. Replace the sample values
   with account UUIDs, without device suffixes or the `user:` prefix.

   ```sh
   export CROWDGPT_ASYNC_PEER_MODE=shadow
   export CROWDGPT_ASYNC_PEER_USERS='uuid-a,uuid-b,uuid-c'
   export CROWDGPT_ASYNC_PEER_LIMIT=1
   ```

   The allowlist takes 2–256 distinct entries. Wildcard access is disabled.
   The limit bounds open asynchronous pools (1–64, default 8).
   **Shadow uses real compute, data chunks, network capacity and submission quota.**
   It records verification outcomes and discards these updates without points.
   Regular tasks can still change weights and award points on the same coordinator.
4. Review the coordinator logs for `Async shadow`, quarantines and expiry.
   Inspect verification cost, late work, wait time and the number of unique tokens
   actually applied per hour. Compare with the same workload in ordinary mode.
   A fast upload acknowledgement alone tells you nothing about useful throughput.
5. Only after a separate operator decision, start a fresh private trial with
   `CROWDGPT_ASYNC_PEER_MODE=apply`. A successful pair goes through the normal online
   queue, including its staleness and aggregation checks. A verified receipt or credit
   does not guarantee that the aggregation will apply the pair.

## Eligibility and expiry

- Only an authenticated, allowlisted client advertising
  `X-Client-Async-Peer: spk3-peer-v1` is eligible. Solo grants are preserved.
  Otherwise check disputes and already uploaded work first, followed by ordinary
  rescue seats, parallel verification and finally new work. Older clients follow
  the ordinary scheduler.
- Before allocating a chunk, look for a compatible volunteer seen in the last
  90 seconds who opted in this round. A waiting client can join on its next poll.
  A busy client counts only if it is estimated to finish within five minutes,
  based on its measured speed, task size and a two-minute transfer/setup allowance.
  Each open seat can claim a different candidate for planning. This is a hint,
  never a reservation. Recheck all admission rules when a verifier actually joins.
- Limit the block by both devices' rates, estimated availability, the pool and
  round deadlines, the rescue download margin, 20 seconds for polling and the
  rescue budget fraction. Round down to whole accumulation windows. With less
  than two optimizer steps or no credible candidate, keep ordinary matchmaking.
  A slow device, failed transfer or stale checkpoint can still prevent a match.
- This path requires the online orchestrator, two-member pools, fixed target batch,
  strict v1.7 SPK3 with sparse base and Q4 engram, and a published Hugging Face BF16
  checkpoint with an immutable revision, file sizes and both SHA-256 digests.
  The publication can be at most half the configured stale-step limit behind
  when starting or joining work. The original task deadline still applies.
- Match on the existing hardware compatibility rules, target precision, optimiser
  support, kernel and estimated time remaining, including the rescue download margin.
  The two accounts must differ and have distinct observed network tags. Those
  checks can exclude people behind the same NAT and cannot establish independence.
- A successful upload is pending. On disagreement, a third account can repeat the
  original task. Only a single unambiguous matching pair may proceed. Ambiguous
  results, timeouts and unverified uploads never convert to solo updates.
  A recipe digest detects inconsistent assignments. Existing ticket, codec and
  numerical checks remain essential.

## Stop and recovery

Stop new participation at the clients and let outstanding work drain before
changing mode, removing users or rolling back. Restart the coordinator with
`CROWDGPT_ASYNC_PEER_MODE=off` to return to the ordinary scheduler. Incompatible
pending work is abandoned on restore. Changing mode does not reverse any prior
updates or remove previously verified entries already in the aggregation queue.

Keep the orchestrator database, delta files, model and checkpoint sources together.
Pending work requires the same recipe, revision, allowlist and mode on restart.
One transaction closes the pool, records verification results and queues a
corroborated pair in apply mode. An expired or inconclusive check leaves the
submission unverified and gives no trust credit.
As with other online pools, recovery skips an interrupted aggregation marked
`applying` because the weights might already contain part of it. Account statistics
and model writes are outside the queue transaction.
