"""Lazy, single-model ownership on the existing Gateway event loop."""
from __future__ import annotations

import asyncio
import json
import logging
import sys
import time
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from .assets import MODEL_ID, Catalog
from .memory_trace import FirstAudio, MemoryTrace
from .process import ModelLock, NativeProcess
from .resources import MAX_SAMPLE_GAP, Guard, resource_values
from .settings import selected_rate
from .voices import DEFAULT
from .warmup_evidence import WarmupEvidence

log = logging.getLogger(__name__)
# Includes serial 4B graph creation under a low free-memory load. All live
# resource limits continue to apply on every observation during warmup.
BOOT_SECONDS = 90


class VoiceService:
    """Passive watchers see availability. Only explicit start grants one active lease."""

    def __init__(self, runner, root: Path):
        from .post_queue import PostQueue

        self.runner, self.root = runner, root
        self.transcriptions = PostQueue()
        self.watchers = set()
        self.passive = set()
        self.preparation = "inventory"
        self.worker = self.task = self.lease = None
        self.epoch = ""
        self.reason = "starting"
        self.model_availability = "unknown"
        self.retired = None
        self.sample = None
        self.sample_observed_at = self.sample_at = None
        self.closed = self.fault = False
        self.wake = asyncio.Event()
        self.policy = Guard()
        self.warmups = WarmupEvidence()
        self.trace = MemoryTrace()
        self.timing = FirstAudio()
        self._vacant_at = None

    def watch(self, client, *, passive=False):
        if self.closed or sys.platform != "win32":
            raise PermissionError("native voice unavailable")
        self.watchers.add(client)
        if passive:
            self.passive.add(client)
        self._vacant_at = None
        if self.task is None or self.task.done():
            self.model_availability = "unknown"
            self.task = asyncio.create_task(self._run(), name="native-voice")
        self._record()

    async def unwatch(self, client):
        try:
            await self.end(client)
        finally:
            self.watchers.discard(client)
            self.passive.discard(client)
            if not self.watchers:
                self._vacant_at = time.monotonic()
            self._record()

    def status(self, client):
        if client not in self.watchers:
            return "revoked"
        return self.readiness(client)

    def readiness(self, client=None):
        if self.closed or self.runner._draining:
            return "revoked"
        if client is None and not self.watchers and self.worker is None:
            return "idle"
        if self.reason != "ready":
            return self.reason
        if self.fault or self.worker is None or not self.worker.alive:
            return "offline"
        if not self._fresh():
            return "pressure"
        if self.model_availability != "available":
            return "unsupported" if self.model_availability == "unavailable" else "starting"
        if self.lease is not None and self.lease is not client:
            return "busy"
        return "ready"

    def _fresh(self):
        return (self.sample_at is not None and 0 <= time.monotonic() - self.sample_at <= MAX_SAMPLE_GAP
                and self.sample is not None)

    async def start(self, client, epoch, language, history, *, persona="", backend="", voice=DEFAULT):
        # Capture the bound profile's rate for one epoch before taking the lease.
        rate = await asyncio.to_thread(selected_rate)
        if client in self.passive or self.status(client) != "ready" or self.lease is not None:
            return False
        self.lease, self.epoch = client, epoch
        self._record()
        try:
            identity = {"persona": persona} if persona else {}
            if backend:
                identity["backend"] = backend
            answer, data = await self.call(client, "start", language=language, history=history,
                                           voice=voice, rate=rate, **identity)
            if data or answer["op"] != "started":
                raise ValueError("native session did not start")
            return True
        except BaseException:
            await self.end(client)
            raise

    async def end(self, client):
        if self.lease is not client:
            return
        try:
            if self.worker is not None and not self.fault:
                response, _ = await self.call(client, "end")
                if response["op"] != "ended":
                    raise ValueError("native session did not end")
        except Exception as exc:  # health: allow BLE001 -- Retire a failed worker without logging user audio or transcript payloads.
            log.warning("Native voice lease release failed (%s)", type(exc).__name__)
            self.fault = True
            self.wake.set()
        finally:
            if self.lease is client:
                self.lease, self.epoch = None, ""
                self._record()

    async def call(self, client, op, data=b"", **fields):
        proc, epoch = self.worker, self.epoch
        stopping = op in {"end", "abort"}
        if self.lease is not client or proc is None or self.fault or not epoch or not stopping and not self._fresh():
            raise PermissionError("no native lease")
        request = {**fields, "op": op, "epoch": epoch}
        received = time.monotonic() if self.trace.enabled and op == "listen" else None
        try:
            reply, block = await asyncio.wait_for(
                asyncio.to_thread(proc.request, request, data), timeout=10,
            )
        except BaseException:
            if self.worker is proc:
                self.fault = True
                self.wake.set()
            raise
        if (self.worker is not proc or self.lease is not client or self.epoch != epoch
                or self.fault or (not stopping and not self._fresh()) or reply.get("epoch") != epoch):
            raise PermissionError("native lease expired")
        if received is not None and self.trace.enabled:
            self.timing.observe(reply, received, time.monotonic())
        elif op in ("start", "abort"):
            self.timing = FirstAudio()
        return reply, block

    def _record(self):
        owner = getattr(self.runner, "_desktop_service", None)
        if not isinstance(owner, dict):
            return
        from gateway.run_desktop_service import record_desktop_state

        child = self.worker
        owner["voice"] = {
            "model": MODEL_ID, "state": "pressure" if self.reason == "ready" and not self._fresh() else self.reason, "attached": len(self.watchers),
            "model_availability": self.model_availability,
            "leased": self.lease is not None, "transport": "private_pipes", "containment": "job",
            "pid": child.identity[0] if child else None,
            "start_time": round(child.identity[1] * 100) if child else None,
            "retired": self.retired, "resources": asdict(self.sample) if self.sample else None,
            "sample_observed_at": self.sample_observed_at,
            "cold_start_evidence": self.warmups.snapshot(),
            "memory_trace": self.trace.enabled,
            "recovery": {
                "process_failures": self.policy.failures,
                "resource_retirements": self.policy.resource_retirements,
                "hard_latched": self.policy.latched and self.policy.failures >= 4,
                "healthy_samples": self.policy.healthy,
                "retry_remaining": max(0., self.policy.retry_at - time.monotonic()),
            },
        }
        record_desktop_state(self.runner, "attached" if self.watchers else "detached")

    async def _trace(self, phase, sample=None, gpu=None, *, final=False):
        await asyncio.to_thread(self.trace.record, phase, sample, self.warmups, gpu,
                                first_ms=self.timing.take(), final=final)
        if not self.trace.enabled:
            self.timing = FirstAudio()

    def _set(self, reason):
        if self.reason != reason:
            self.reason = reason
            self._record()

    def _finish_warmup(self, outcome):
        row = self.warmups.finish(outcome, time.monotonic())
        if row is not None:
            log.info("Native voice cold-start evidence model=%s %s", MODEL_ID,
                     json.dumps(row, separators=(",", ":")))

    async def _retire(self, reason):
        self._finish_warmup(reason)
        self.reason = reason
        proc, self.worker = self.worker, None
        self.lease, self.epoch = None, ""
        self.fault = False
        self._record()
        if proc:
            clean = await asyncio.to_thread(proc.close)
            self.retired = dict(pid=proc.identity[0], start_time=round(proc.identity[1]*100),
                                graceful=clean, exited=not proc.alive,
                                job_stopped=getattr(proc, "job_stopped", False))
            self._record()

    async def _retire_resource(self, child, reason, now):
        """An in-flight boot holds the pipe lock. Verify Job stop and exit separately."""
        booting = self.warmups.current is not None
        await self._retire(reason)
        retired = self.retired or {}
        if (retired.get("pid") == child.identity[0]
                and retired.get("start_time") == round(child.identity[1] * 100)
                and retired.get("exited")
                and (retired.get("graceful") or (booting and retired.get("job_stopped")))):
            self.policy.failed(reason, now)
        else:
            self.policy.failed("device", now)
            self._set("device")
        self._record()

    async def close(self):
        self.closed = True
        self.wake.set()
        await self.transcriptions.close()
        if self.task:
            await asyncio.shield(self.task)

    async def _pause(self, delay):
        self.wake.clear()
        try:
            await asyncio.wait_for(self.wake.wait(), delay)
        except TimeoutError:
            pass

    async def _failed(self, child, exc):
        log.warning("Native voice worker unavailable (%s)", type(exc).__name__)
        lost = bool(child and self.reason == "ready" and not child.alive)
        failure = "offline" if lost else "device"
        await self._retire(failure)
        await self._trace("timeout" if isinstance(exc, TimeoutError) else failure)
        self.policy.failed(failure, time.monotonic(),
                           retired_ready_job=lost and bool(self.retired and self.retired["exited"]))
        self._record()

    async def _check_boot(self, boot, now, deadline):
        if boot.done():
            self.warmups.stages = await boot
            log.info("Native voice model warmup ready duration_ms=%d", round((now - (deadline - BOOT_SECONDS)) * 1000))
            self._finish_warmup("ready")
            await self._trace("ready")
            self._set("ready")
            return None
        if now >= deadline:
            raise TimeoutError("model bootstrap deadline")
        return boot

    async def _observe(self, telemetry, child, now):
        try:
            self.sample = await asyncio.to_thread(telemetry.sample, child.identity if child else None)
        except Exception:
            self.sample = self.sample_at = self.sample_observed_at = None
            await self._trace("sampling_failed")
            raise
        self.sample_at = now
        if resource_values(self.sample) is None:
            self.sample = self.sample_at = self.sample_observed_at = None
            raise OSError("invalid resource observation")
        self.sample_observed_at = datetime.now(UTC).isoformat()
        self.warmups.observe(self.sample, time.monotonic())
        if not self._fresh():
            self.policy.restart_observations(telemetry.gpu_profile)
            return "pressure"
        reason = self.policy.observe(self.sample, live=child is not None, now=now,
                                     warming=self.warmups.current is not None)
        phase = "warming" if self.warmups.current else "guard"
        if self.reason == "ready":
            phase = "leased" if self.lease is not None else "ready"
        gpu = getattr(telemetry, "owned_dedicated", None) if child else None
        await self._trace(reason or phase, self.sample, gpu)
        return reason or ("" if self._fresh() else "pressure")

    async def _run(self):
        from .windows import WindowsResources

        lock = ModelLock()
        telemetry = boot = None
        deadline = 0.
        policy = self.policy
        policy.restart_observations()
        try:
            while not self.closed and self.runner._running and not self.runner._draining:
                now = time.monotonic()
                if not self.watchers:
                    if self.worker is None or now - self._vacant_at >= 30:
                        break
                if not telemetry:
                    if not lock.acquire():
                        self._set("busy")
                        await self._pause(2.)
                        continue
                    self.preparation = "inventory"
                    await self._trace("inventory")
                    self._set("starting")
                    try:
                        inventory_started = time.monotonic()
                        catalog = await asyncio.to_thread(Catalog.open, self.root)
                        log.info("Native voice inventory verified duration_ms=%d",
                                 round((time.monotonic() - inventory_started) * 1000))
                    except Exception:
                        self.model_availability = "unavailable"
                        self._record()
                        raise
                    self.model_availability = "available"
                    self._record()
                    if self.closed or not self.watchers:
                        break
                    self.preparation = "resources"
                    telemetry = await asyncio.to_thread(WindowsResources, catalog)
                    policy.restart_observations(telemetry.gpu_profile)
                    await self._pause(1.)
                    continue
                child = self.worker
                try:
                    if child and (self.fault or not child.alive):
                        raise EOFError("native process unavailable")
                    reason = await self._observe(telemetry, child, now)
                    if child is not None:
                        if reason:
                            await self._retire_resource(child, reason, now)
                            await self._trace(self.reason)
                        elif boot is not None:
                            boot = await self._check_boot(boot, now, deadline)
                    elif reason:
                        self._set(reason)
                    elif self.watchers and not self.closed and not self.runner._draining:
                        self.preparation = "model"
                        self._set("starting")
                        self.warmups.begin(self.sample, time.monotonic())
                        self.worker = await asyncio.to_thread(NativeProcess, catalog)
                        self._record()
                        deadline = time.monotonic() + BOOT_SECONDS
                        log.info("Native voice resource guard passed; model warmup started")
                        boot = asyncio.create_task(asyncio.to_thread(self.worker.boot))
                except Exception as exc:  # health: allow BLE001 -- The supervisor logs only the type in _failed to keep voice payloads private.
                    await self._failed(child, exc)
                if self.worker is None and boot is not None:
                    await asyncio.gather(boot, return_exceptions=True)
                    boot = None
                await self._pause(1.)
        except Exception as exc:  # health: allow BLE001 -- The optional worker must fail closed without exposing local inventory paths.
            self._set("unsupported")
            log.warning("Native model inventory unavailable (%s)", type(exc).__name__)
        finally:
            vacant = not self.watchers
            try:
                self._finish_warmup("cancelled")
                await self._retire("unsupported" if self.reason == "unsupported" else "offline")
                if boot:
                    await asyncio.gather(boot, return_exceptions=True)
                if telemetry:
                    telemetry.close()
                await self._trace("unsupported" if self.reason == "unsupported" else "stopped", final=True)
            finally:
                lock.close()
            # A new observer can arrive while the retiring Job is closing.
            if vacant and self.watchers and not self.closed and not self.runner._draining:
                self.model_availability = "unknown"
                self.task = asyncio.create_task(self._run(), name="native-voice")
