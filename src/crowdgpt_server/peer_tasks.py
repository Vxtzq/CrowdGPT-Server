"""Bounded opt-in v1.7 peer work using ordinary online pools and SPK3.

The host (s) owns its locks, tickets, hardware, storage and numerical policy.
One participant can train immediately. A compatible verifier can join before
or after the first upload. No async pool can become a power or adaptive solo.
"""
import copy
import os
import secrets
import time

from crowdgpt_server import peer_protocol as protocol

PREFIX = "p_async1_"


def settings(environ):
    mode = environ.get("CROWDGPT_ASYNC_PEER_MODE", "off").strip().lower()
    users = frozenset(x.strip() for x in environ.get("CROWDGPT_ASYNC_PEER_USERS", "").split(",") if x.strip())
    try:
        cap = int(environ.get("CROWDGPT_ASYNC_PEER_LIMIT", "8"))
    except ValueError:
        cap = 0
    if mode not in ("apply", "shadow") or not 1 <= cap <= 64 or not 2 <= len(users) <= 256 or "*" in users:
        return "off", frozenset(), 0
    return mode, users, cap


def _allowed(s, key, headers, metadata_only):
    mode, users, _ = s.ASYNC_PEERS
    hw = s.client_hardware.get(key) or {}
    return (mode != "off" and metadata_only and headers.get(protocol.HEADER) == protocol.PROTOCOL
            and s._user_id_from_key(key) in users and s._client_ip_for(key)
            and s.MODEL_VERSION == "v1.7" and s.USE_SPK3 and s.CLIENT_CODEC == "sparse"
            and s.CLIENT_ENGRAM_CODEC == "q4" and s.CLIENT_SPARSE_FRAC == 0.0625
            and s.HF_ENABLED and s.ORCH is not None and s.CROWDGPT_AGG_MODE == "online"
            and s.MATCHMAKING["POOL_SIZE"] == 2 and s.CROSS_CHECK["TARGET_BATCH_SIZE"] > 0
            and hw.get("bs", 0) >= s.CROSS_CHECK["TARGET_BATCH_SIZE"] and hw.get("checkpoint_diff")
            and hw.get("supports_target_lr") and hw.get("supports_target_warmup")
            and hw.get("engram") and hw.get("engram_codec") == "q4" and not hw.get("engine")
            and hw.get("autocast") in ("fp32", "bf16") and not s._is_power_client(key))


def _valid(s, pool, now):
    state = pool["async_peer"]
    pin = pool.get("pinned_hf") or {}
    mode, users, _ = s.ASYNC_PEERS
    return (mode != "off" and state["mode"] == mode and pool["round"] == s.round_state["current_round"]
            and all(s._user_id_from_key(c) in users for c in pool["clients"])
            and s.HF_ENABLED and pin.get("repo") == s.HF_REPO_ID
            and s.MODEL_VERSION == "v1.7" and s.CROWDGPT_AGG_MODE == "online"
            and now < s._pool_deadline(pool, now) and 0 <= s.global_step - pin["step"] <= s.CROWDGPT_MAX_STALE_STEPS)


def restore_ok(s, pool, round_number):
    """No old client may accidentally take over peer work after rollback."""
    state = pool["async_peer"]
    try:
        mode, users, _ = s.ASYNC_PEERS
        uids = [s._user_id_from_key(c) for c in pool["clients"]]
        tags = pool["network_tags"]
        if (mode == "off" or mode != state["mode"] or pool["round"] != round_number
                or state["required"] not in (2, 3) or not 1 <= len(uids) <= state["required"]
                or not set(uids).issubset(users) or len(set(uids)) != len(uids)
                or not all(tags) or len(tags) < len(uids) or len(set(tags)) != len(tags)
                or len(state["networks"]) != len(tags) or set(state["networks"].values()) != set(tags)
                or not set(pool["clients"]).issubset(state["networks"])
                or not set(pool["deltas"]).issubset(pool["clients"])
                or not s.HF_ENABLED or pool["pinned_hf"]["repo"] != s.HF_REPO_ID):
            return False
        md = s._build_task_payload(pool, pool["clients"][0])
        return protocol.assignment(md, opted_in=True)["recipe"] == state["recipe"]
    except (ValueError, KeyError, TypeError):
        return False


def payload(s, pool, key, md):
    state = pool["async_peer"]
    if md["weights"] != pool.get("pinned_hf"):
        raise ValueError("async checkpoint changed")
    slot = int(key != state["trainer"])
    md["createdAt"] = state["createdAt"]
    md["currentRound"] = pool["round"]
    md["datasetConfig"]["epoch"] = state["epoch"]
    md["datasetConfig"]["totalChunks"] = state["totalChunks"]
    md["shardConfig"].update(total=2, slot=slot)
    md["crossCheck"].update(isSolo=False, cohortSize=2, cohortPosition=slot)
    digest = protocol.recipe(md)
    if state.get("recipe", digest) != digest:
        raise ValueError("async training recipe changed")
    md["asyncPeer"] = dict(protocol=protocol.PROTOCOL, role="verifier" if slot else "trainer",
                           recipe=digest, mode=state["mode"])
    return md


def _fits(s, pool, key, now):
    state = pool["async_peer"]
    if (len(pool["clients"]) >= state["required"] or not _valid(s, pool, now)
            or len(pool.get("left", [])) >= 4):
        return False
    uid = s._user_id_from_key(key)
    if any(s._user_id_from_key(k) == uid for k in pool["clients"] + pool.get("left", [])):
        return False
    tag = s._pool_network_tag(pool["pool_id"], s._client_ip_for(key))
    if not tag or not all(pool["network_tags"]) or tag in pool["network_tags"]:
        return False
    # Reuse the normal fixed-recipe and throughput/deadline tests, without
    # exposing a rescue seat to non-participating clients.
    # The published revision may predate pool activation. Budget staleness
    # against the same step that will be used for aggregation.
    candidate = dict(pool, base_step=pool["pinned_hf"]["step"],
                     rescue=dict(open=True, deadline=s._pool_deadline(pool, now)))
    sig = s._hw_signature(key)
    if pool["target_autocast"] != sig[2]:
        return False
    return s._rescue_seat_fits(candidate, key, sig, now)


def _join(s, pool, key, now):
    tag = s._pool_network_tag(pool["pool_id"], s._client_ip_for(key))
    state = pool["async_peer"]
    state = dict(state, networks={**state["networks"], key: tag})
    # If the original producer disappeared before uploading, fill its abandoned role.
    if state["trainer"] not in pool["clients"]:
        state["trainer"] = key
    candidate = dict(pool, clients=[*pool["clients"], key], network_tags=[*pool["network_tags"], tag],
                     async_peer=state)
    md = s._build_task_payload(candidate, key)
    verify = protocol.assignment(md, opted_in=True)
    if verify["recipe"] != pool["async_peer"]["recipe"] or not s._persist_rescue(candidate):
        raise ValueError("cannot persist async peer assignment")
    pool.update(candidate)
    pool["last_activity"] = now
    s.db["tasks"][pool["task_id"]]["poolClients"] = list(pool["clients"])
    s.client_pool_map[key] = pool["pool_id"]
    s._clear_waiting(key)
    return pool


def _start(s, key, now, pin):
    pid = PREFIX + secrets.token_hex(10)
    p = dict(pool_id=pid, clients=[key], hardware_sig=s._hw_signature(key), status="peer_starting",
             created_at=now, last_activity=now, round=s.round_state["current_round"],
             chunk_idx=None, task_id=None, target_seed=None, target_autocast=None, deltas={})
    s._persist_pool_created(p)
    try:
        if not s._activate_pool(p):
            return None
        # Store only server-generated pins. Never re-resolve main for late work.
        p["pinned_hf"] = copy.deepcopy(pin)
        p["weight_step"] = pin["step"]
        if not p.get("network_tags") or not all(p["network_tags"]):
            raise ValueError("missing async network tags")
        p["async_peer"] = dict(trainer=key, required=2, mode=s.ASYNC_PEERS[0],
                               networks={key: p["network_tags"][0]},
                               createdAt=s.db["tasks"][p["task_id"]]["createdAt"],
                               epoch=s.data_position["epoch"], totalChunks=s.dataset_info["totalChunks"])
        md = s._build_task_payload(p, key)
        p["async_peer"]["recipe"] = protocol.assignment(md, opted_in=True)["recipe"]
        s.ORCH.scheduling.set_pool_weight_step(pid, pin["step"], pin)
        if not s._persist_rescue(p):
            raise ValueError("cannot persist async task")
        s.pools[pid] = p
        s.client_pool_map[key] = pid
        return p
    finally:
        if pid not in s.pools:
            s._persist_pool_removed(pid)
            s.db["tasks"].pop(p.get("task_id"), None)


def select(s, key, headers, metadata_only):
    """Called under pool_lock. None leaves the entire legacy path intact."""
    current = s.pools.get(s.client_pool_map.get(key))
    if current and "async_peer" not in current:
        return None
    now = time.time()
    allowed = _allowed(s, key, headers, metadata_only)
    if current:
        if not allowed or not _valid(s, current, now):
            _, closing = s._release_task(current["task_id"], key, now)
            if closing:
                s._spawn_pool_completion(closing)
            return None
        return current
    if not allowed:
        return None
    # The legacy scheduler also gives an existing half-finished pair first refusal.
    rescue = s._take_rescue_seat(key, s._hw_signature(key), None)
    if rescue is not None:
        return rescue
    pending = [p for p in s.pools.values() if "async_peer" in p]
    # Prioritise disputes, then completed uploads, then overlapping verification.
    for pool in sorted(pending, key=lambda p: (-len(p["deltas"]), p["created_at"])):
        if pool["status"] == "training" and _fits(s, pool, key, now):
            return _join(s, pool, key, now)
    uid = s._user_id_from_key(key)
    if len(pending) >= s.ASYNC_PEERS[2] or any(
            s._user_id_from_key(p["async_peer"]["trainer"]) == uid for p in pending):
        return None
    pin = s._build_hf_weights_metadata("bf16", target_step=s.global_step)
    try:
        protocol.checkpoint_pins(pin)
    except ValueError:
        # Legacy deployments may still be publishing file hashes.
        return None
    if pin["repo"] != s.HF_REPO_ID or not 0 <= s.global_step - pin["step"] <= s.CROWDGPT_MAX_STALE_STEPS // 2:
        return None
    return _start(s, key, now, pin)


def validate_upload(s, pool, key, body, client_ip):
    """Run again under pool_lock before the durable submission is recorded."""
    if not _valid(s, pool, time.time()) or key not in pool["clients"]:
        raise ValueError("expired async assignment")
    tag = s._pool_network_tag(pool["pool_id"], client_ip)
    if not tag or tag != pool["async_peer"]["networks"].get(key):
        raise ValueError("async peer network changed")
    expected = s._build_task_payload(pool, key)
    if body.get("asyncPeer") != expected["asyncPeer"] or body.get("taskId") != pool["task_id"]:
        raise ValueError("async assignment changed")
    cc = expected["crossCheck"]
    protocol.check_execution(cc, body)
    if (body.get("hasEngram") is not True or type(body.get("engramSparseCount")) is not int
            or not 0 < body["engramSparseCount"] <= s.ENG_NUM_BUCKETS
            or body.get("localSteps") != cc["targetLocalSteps"]
            or body.get("tokensProcessed") != cc["targetLocalSteps"] * cc["targetBatchSize"] * 4096
            or body.get("baseCodec") != "sparse" or body.get("engramCodec") != "q4"):
        raise ValueError("async payload differs from assigned work")


def ready(s, pool):
    if pool["status"] != "training":
        return False
    if (len(pool["deltas"]) >= pool["async_peer"]["required"]
            or not _valid(s, pool, time.time()) or len(pool.get("left", [])) >= 4):
        pool["status"] = "completing"
        return True
    return False


def _pair(s, paths):
    # A configured objective gate is additional to the geometric cross-check.
    # An unmeasured objective must never turn a disagreement into acceptance.
    if s._cross_check_path() != "legacy":
        geometric = s._legacy_cross_check_cohort(paths, s.MODEL_SIZE)
        if len(geometric[0]) != 2:
            return []
    kept, weights, flagged, discarded = s._cross_check_cohort(paths, s.MODEL_SIZE)
    if len(kept) != 2 or set(kept) != set(paths) or len(weights) != 2 or flagged or discarded:
        return []
    return list(zip(kept, weights))


def _verify(s, pool):
    state = pool["async_peer"]
    paths = [pool["deltas"][k] for k in pool["clients"] if k in pool["deltas"]]
    if len(paths) != state["required"] or not _valid(s, pool, time.time()):
        return []
    with s._cross_check_lock:
        if not s._mem_guard(0.4, "async SPK3 verification"):
            # This says nothing about either participant. Retry the same check on
            # the next cleanup tick, subject to the original expiry and staleness.
            raise RuntimeError("Insufficient memory for async verification")
        if len(paths) == 2:
            return _pair(s, paths)
        # Re-evaluate the quarantined pair against one independent replacement.
        # Apply at most one corroborated pair, with the usual n=2 thresholds.
        if len(paths) == 3:
            a = _pair(s, [paths[0], paths[2]])
            b = _pair(s, [paths[1], paths[2]])
            return (a or b) if bool(a) != bool(b) else []
    return []


def _credit(s, pool, survivors):
    """Only verified uploads in apply mode earn credit."""
    for path, _ in survivors:
        md = s._delta_metadata(path)
        key = md["nodeKey"]
        uid = s._user_id_from_key(key)
        count = s._verified_orch_submissions(uid)
        tokens, steps = md["tokensProcessed"], md["localSteps"]
        with s.users_lock:
            user = s.users_db["users"].get(uid)
            if user:
                stats = user["stats"]
                s.ADAPTIVE_POLICY.record_paired_pass(stats, verified_submissions=count)
                for k, n in (("contributions", 1), ("totalTokens", tokens), ("totalSteps", steps)):
                    stats[k] = stats.get(k, 0) + n
                s._credit_daily(stats, tokens, steps)
                s.save_users_db()
        with s.stats_lock:
            s.global_stats["totalTokens"] += tokens
            s.global_stats["totalSteps"] += steps
            if s.plausible_loss(md.get("loss")):
                s.global_stats["lastLoss"] = md["loss"]
                s.global_stats["lossHistory"] = (s.global_stats["lossHistory"] + [md["loss"]])[-100:]
    s._adaptive_record_paired_reference(pool, [p for p, _ in survivors])
    s._mark_status_dirty()


def finish(s, pool):
    """Keep the durable pool in training until the atomic online queue handoff."""
    pid = pool["pool_id"]
    state = pool["async_peer"]
    with s.pool_lock:
        if s.pools.get(pid) is not pool or pool.get("peer_checking"):
            return
        pool["peer_checking"] = True
        pool["completing_at"] = time.time()
    try:
        survivors = _verify(s, pool)
        stats = s._pool_delta_stats(survivors) if survivors else None
        entry = None
        with s.pool_lock:
            if s.pools.get(pid) is not pool:
                return
            valid = _valid(s, pool, time.time())
            if not valid:
                survivors = []
            if (not survivors and valid and len(pool["deltas"]) == 2 and state["required"] == 2
                    and not pool.get("closed_by") and len(pool.get("left", [])) < 4):
                pending = dict(state, required=3)
                if s._persist_rescue(dict(pool, async_peer=pending)):
                    pool.update(async_peer=pending, status="training")
                    pool.pop("peer_checking", None)
                    pool.pop("completing_at", None)
                    s.log.warning("Async %s quarantined, waiting for a third account", pid)
                    return
            if survivors and state["mode"] == "apply":
                entry = dict(pool_id=pid, chunk_idx=pool["chunk_idx"], deltas=survivors,
                             target_steps=pool["target_steps"], target_bs=s.CROSS_CHECK["TARGET_BATCH_SIZE"],
                             weight_step=pool["weight_step"], base_step=pool["weight_step"],
                             activated_at=pool["activated_at"], **stats)
            queue_id = s.ORCH.scheduling.finish_peer_pool(pid, entry)
            if entry is not None:
                entry["queue_id"] = queue_id
                s._protect_agg_deltas([entry])
            s.pools.pop(pid)
            for key in pool["clients"]:
                if s.client_pool_map.get(key) == pid:
                    s.client_pool_map.pop(key, None)
            pool["outcome"] = "complete" if survivors else "discarded"
        s.log.info("Async %s %s: %d verified, queued=%s", state["mode"], pid, len(survivors), entry is not None)
        if state["mode"] == "apply":
            s._pub_pool_result(pool, survivors)
            if survivors:
                _credit(s, pool, survivors)
    except Exception:
        s.log.exception("Async verification could not finish for %s", pid)
        with s.pool_lock:
            if s.pools.get(pid) is pool:
                pool.update(status="training")
                pool.pop("peer_checking", None)
                pool.pop("completing_at", None)
                return
    if "outcome" in pool:
        keep = {p for p, _ in survivors} if entry else set()
        for path in pool["deltas"].values():
            if path not in keep:
                try:
                    os.remove(path)
                except OSError:
                    pass
        s._persist_pool_removed(pid)
        if pool.get("closed_by") != "round_end":
            # The round watchdog records its own result for a force-closed task.
            s._note_pool_end(pool, pool["outcome"])
        if entry:
            # Publish the already durable entry after statistics have read its files.
            # A concurrent drain may immediately consume and delete them.
            with s.pool_lock:
                s._online_agg_queue.append(entry)
            s._drain_online_agg_queue()
