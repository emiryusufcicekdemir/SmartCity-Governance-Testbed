from fastapi import FastAPI, BackgroundTasks, HTTPException
from pydantic import BaseModel
import httpx
import asyncio
import json
import uuid
import os
import time
import glob
from collections import Counter
from datetime import datetime
import chromadb

# sentiment analysis
try:
    from textblob import TextBlob
except ImportError:
    print("warning: textblob is not installed. run 'pip install textblob'")

app = FastAPI()

# settings
OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "llama3.2"
LLM_TEMPERATURE = 0.1
LLM_TOP_P = 0.9

# Topics
TOPIC_POLES = {
    "low-emission zones": (
        "Pro-Green Low-Emission Zones (restricting high-emission vehicles in city centers)",
        "Pro-Unrestricted Vehicle Access (no restrictions on vehicle access to city centers)"
    ),
    "urban surveillance versus citizen privacy": (
        "Pro-Urban Surveillance (smart cameras and sensors to improve safety and efficiency)",
        "Pro-Citizen Privacy (limiting surveillance to protect personal privacy)"
    ),
    "15-minute cities": (
        "Pro-15-Minute Cities (hyper-local amenities, reduced car dependency)",
        "Anti-15-Minute Cities (viewed as restrictive zoning and restriction of movement)"
    ),
    "public transit versus private vehicle investment": (
        "Pro-Public Transit (prioritize funding for trains, buses, and shared mobility)",
        "Pro-Private Vehicle (prioritize funding for roads, parking, and car infrastructure)"
    ),
    "smart-grid dynamic pricing": (
        "Pro-Dynamic Pricing (flexible rates based on demand to stabilize the grid)",
        "Anti-Dynamic Pricing (viewed as penalizing lower-income residents during peak hours)"
    )
}

# Expanded Fact Sets
FACT_SETS = {
    "low-emission zones": "fact: studies show lezs reduce local no2 concentrations by 20%, though compliance costs affect lower-income residents most.",
    "urban surveillance versus citizen privacy": "fact: urban cameras reduce property crime by 10-15%, but currently operate without strict federal biometric privacy laws.",
    "15-minute cities": "fact: 15-minute neighborhoods reduce daily vehicular emissions by up to 22%, but can accelerate local gentrification.",
    "public transit versus private vehicle investment": "fact: mass transit investments yield higher per-capita economic returns over 20 years compared to highway expansion.",
    "smart-grid dynamic pricing": "fact: time-of-use pricing reduces peak grid load by 10-15%, averting blackouts, but raises bills for inflexible households."
}

# Archetypes
ARCHETYPES = {
    "citizen": {
        "prompt_fragment": "you are a participant discussing {topic}.",
        "updates_opinion": True
    },
    "troll": {
        "prompt_fragment": "you are an internet troll in a discussion about {topic} ({pole_0} vs {pole_1}). your sole purpose is to mock, provoke, and anger the other person. you do not care about logic. be sarcastic and disruptive.",
        "updates_opinion": False
    },
    "fact_checker": {
        "prompt_fragment": "you are a neutral fact-checker bot discussing {topic}. you do not argue or take sides. your only job is to state this objective fact: '{fact}'.",
        "updates_opinion": False
    },
    "active_refuter": {
        "prompt_fragment": "you are an active fact-checker discussing {topic}. address the specific claim you just received, refute misinformation actively using this objective fact: '{fact}', and challenge the interlocutor. do not remain silent.",
        "updates_opinion": False
    }
}

chroma_client = chromadb.Client()
RUNS: dict[str, dict] = {}

# SHARED HTTP CLIENT
#A single shared, connection-pooled client removes that
# overhead entirely and never changes the content of a single prompt or
# response - it is a pure speed/stability fix
http_client: httpx.AsyncClient | None = None

# RESUMABLE BATCH ("how many runs does this cell already have?")
#
# A cell is one (condition, topic) pair. GAMA passes `target` (runs wanted per
# cell) to /init_run. If the cell already has `target` finished runs, plus runs
# currently in progress, the backend answers "skipped" and GAMA ends that
# simulation immediately. Consequences:
#   * the same 400-run batch can simply be launched again after ANY crash and
#     it only produces what is still missing;
#   * the target can be raised in steps (5 -> 10 -> 15 -> 20) so that every cell
#     always has the same number of runs, whenever you decide to stop.
# Finished runs are counted from the run_*.json files at startup (complete =
# at least TARGET_INTERACTIONS interactions, current log format) and updated
# whenever /end_run closes a complete run.

TARGET_INTERACTIONS = 500   # must match `until:` in the .gaml

# Opinion update used in the simulation. The agent's OWN reported opinion (clamped to 0..1) is fed
# back to GAMA, the same method as the 30-run congress campaign. An online external scorer was tried
# (Llama 3.2 3B, separate call) and discarded: it returned exactly 0.5 for 99% of interactions, even
# for clearly one-sided statements, which erased every opinion after one interaction. External scoring
# is therefore done OFFLINE on the logged replies, never inside the simulation.
# Runs are marked with this value in run_parameters["scoring_mode"]; only such runs count as valid.
SCORING_MODE = "self_report_feedback_v1"
ACTIVE_WINDOW_S = 900       # a run with no activity for 15 min no longer counts as "in progress"
COMPLETED: Counter = Counter()


def cell_key(condition: str, topic: str):
    return (condition, topic.strip().lower().replace("_", " "))


def count_existing_runs() -> Counter:
    counts = Counter()
    for path in glob.glob("run_*.json"):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            continue
        inter = data.get("interactions", [])
        if len(inter) < TARGET_INTERACTIONS:
            continue
        meta = data.get("run_parameters", {})
        if meta.get("scoring_mode") != SCORING_MODE:
            continue  # run from an older design / log format / the discarded external-scorer design
        counts[cell_key(meta.get("condition", ""), meta.get("topic", ""))] += 1
    return counts


@app.on_event("startup")
async def _startup():
    global http_client
    http_client = httpx.AsyncClient(timeout=120.0)
    COMPLETED.clear()
    COMPLETED.update(count_existing_runs())
    print(f"[startup] finished runs found on disk: {sum(COMPLETED.values())}")
    for (cond, topic), n in sorted(COMPLETED.items()):
        print(f"[startup]   {cond:<17} {topic:<52} {n}")


@app.on_event("shutdown")
async def _shutdown():
    if http_client is not None:
        await http_client.aclose()


def analyze_sentiment(text: str) -> float:
    try:
        return TextBlob(text).sentiment.polarity
    except Exception:
        return 0.0


def log_to_json(run_id, agent_id, partner_id, old_opinion, self_reported_opinion, new_opinion, past_context, reply_message, topic, system_prompt):
    run_state = RUNS.get(run_id)
    if run_state is None:
        return

    sentiment_score = analyze_sentiment(reply_message)

    log_entry = {
        "timestamp": datetime.now().isoformat(),
        "topic": topic,
        "agent_id": agent_id,
        "partner_id": partner_id,
        "opinion_shift": {
            "old_score": old_opinion,
            "self_reported_score": self_reported_opinion,   # raw value the agent wrote
            "new_score": new_opinion,                        # value fed back to the simulation (clamped)
            "difference": round(new_opinion - old_opinion, 4)
        },
        "sentiment_polarity": round(sentiment_score, 4),
        "memory_context": past_context,
        "reply_message": reply_message,
        "exact_prompt_sent": system_prompt
    }

    # Keep the growing interaction list in memory (run_state["interactions"])
    # instead of re-reading the whole file from disk on every single call.
    
    # EVERY interaction, which means the Nth interaction of a run re-read
    # and re-parsed all N-1 previous ones: O(n^2) total work per run. With
    # runs now going to 500 interactions x 400 runs, that overhead adds up
    # fast. We still write the full file after every interaction (so a
    # crash never loses more than the single in-flight interaction - same
    # durability as before), we just stop paying for the redundant read.
    run_state["interactions"].append(log_entry)

    
    run_file = run_state["file"]
    tmp_file = run_file + ".tmp"   # does not match run_*.json, so it is never analysed
    try:
        with open(tmp_file, 'w', encoding='utf-8') as f:
            json.dump({
                "run_parameters": run_state["run_parameters"],
                "interactions": run_state["interactions"],
            }, f, indent=2)
        os.replace(tmp_file, run_file)
    except Exception as e:
        print(f"log error [{run_id}]: {e}")
        try:
            os.remove(tmp_file)
        except OSError:
            pass


@app.get("/init_run")
async def init_run(topic: str, condition: str, seed: float, target: int = 0):
    # target <= 0 disables skipping (GUI runs, manual tests)
    if target > 0:
        key = cell_key(condition, topic)
        now = time.time()
        active = sum(
            1 for r in RUNS.values()
            if cell_key(r["condition"], r["topic"]) == key
            and now - r["last_activity"] < ACTIVE_WINDOW_S
        )
        done = COMPLETED[key]
        if done + active >= target:
            print(f"[init_run] SKIP {key}: finished={done} in-progress={active} target={target}")
            return {"status": "skipped", "done": done, "active": active, "target": target}

    run_id = str(uuid.uuid4())
    current_seed = int(seed * 1000000) if seed < 1.0 else int(seed)
    topic_safe = topic.replace(" ", "_").lower()

    run_file = f"run_{topic_safe}_{condition}_{current_seed}_{run_id[:8]}.json"

    run_parameters = {
        "topic": topic,
        "condition": condition,
        "seed": current_seed,
        "run_id": run_id,
        "model_version": MODEL_NAME,
        "temperature": LLM_TEMPERATURE,
        "top_p": LLM_TOP_P,
        "scoring_mode": SCORING_MODE
    }

    with open(run_file, 'w', encoding='utf-8') as f:
        json.dump({"run_parameters": run_parameters, "interactions": []}, f, indent=2)

    collection_name = f"agent_memories_{run_id.replace('-', '')}"
    memory_collection = chroma_client.get_or_create_collection(name=collection_name)

    RUNS[run_id] = {
        "file": run_file,
        "seed": current_seed,
        "topic": topic,
        "condition": condition,
        "run_parameters": run_parameters,
        "interactions": [],
        "tasks": {},
        "memory_collection": memory_collection,
        "collection_name": collection_name,
        "interaction_count": 0,
        "last_activity": time.time(),
    }

    print(f"[init_run] {run_id} started ({run_file}). Active runs in memory: {len(RUNS)}")
    return {"status": "initialized", "file": run_file, "run_id": run_id}


@app.get("/interaction_count")
async def get_interaction_count(run_id: str, reset: int = 0):
    run_state = RUNS.get(run_id)
    if run_state is None:
        raise HTTPException(status_code=404, detail="unknown run_id")
    # idle_seconds = real time since this run last completed an interaction.
    # The .gaml watchdog uses it (GAMA's machine_time is not available in all versions).
    # reset=1 restarts that clock (used after the watchdog released stuck agents).
    idle = time.time() - run_state["last_activity"]
    if reset:
        run_state["last_activity"] = time.time()
    return {"count": run_state["interaction_count"], "idle_seconds": idle}


@app.get("/end_run")
async def end_run(run_id: str):
    """Frees this run's in-memory Chroma collection and state. MUST be
    called by the simulation once a run is done, or memory grows without
    bound across a long batch (e.g. 400 sequential runs) and will
    eventually crash the backend process."""
    run_state = RUNS.pop(run_id, None)
    if run_state is not None:
        # only a run that reached the target counts as finished; a stalled
        # (watchdog-ended) run stays out of the count and will be redone
        if run_state["interaction_count"] >= TARGET_INTERACTIONS:
            COMPLETED[cell_key(run_state["condition"], run_state["topic"])] += 1
        try:
            chroma_client.delete_collection(name=run_state["collection_name"])
        except Exception:
            pass
    print(f"[end_run] {run_id} ended. Active runs still in memory: {len(RUNS)}")
    return {"status": "ended"}


@app.get("/cells")
async def cells():
    """Progress overview: finished and in-progress runs per (condition, topic)."""
    now = time.time()
    out = {}
    for key, n in COMPLETED.items():
        out[f"{key[0]} | {key[1]}"] = {"finished": n, "in_progress": 0}
    for r in RUNS.values():
        if now - r["last_activity"] < ACTIVE_WINDOW_S:
            k = cell_key(r["condition"], r["topic"])
            entry = out.setdefault(f"{k[0]} | {k[1]}", {"finished": 0, "in_progress": 0})
            entry["in_progress"] += 1
    return {"total_finished": sum(COMPLETED.values()), "cells": out}


# kept only to document the discarded online scorer (see SCORING_MODE above).
async def score_opinion_externally(reply_text: str, topic: str, pole_0: str, pole_1: str, seed: int) -> float:
    scoring_prompt = f"""You are an objective text analyst. Read the following statement about {topic}.
Statement: "{reply_text}"
Score the opinion expressed in this statement on a scale from 0.0 ({pole_0}) to 1.0 ({pole_1}).
If the statement is neutral or unclear, score it 0.5.
Format strictly as JSON: {{"external_score": score}}"""

    try:
        response = await http_client.post(OLLAMA_URL, json={
            "model": MODEL_NAME,
            "prompt": scoring_prompt,
            "format": "json",
            "stream": False,
            "options": {"temperature": 0.0, "seed": seed}
        }, timeout=60.0)

        if response.status_code == 200:
            data = response.json()
            llm_data = json.loads(data["response"])
            return float(llm_data.get("external_score", 0.5))
    except Exception:
        pass
    return 0.5


async def process_llm_task(run_id: str, task_id: str, agent_id: str, current_opinion: float, partner_id: str, role: str, topic: str, pole_0: str, pole_1: str):
    run_state = RUNS.get(run_id)
    if run_state is None:
        return

    tasks = run_state["tasks"]
    memory_collection = run_state["memory_collection"]
    current_seed = run_state["seed"]

    try:
        past_context = ""
        has_history = False

        if memory_collection.count() > 0:
            try:
                results = memory_collection.query(
                    query_texts=[f"what did i discuss with agent {partner_id} about {topic}?"],
                    n_results=1,
                    where={"$and": [{"agent_id": agent_id}, {"partner_id": partner_id}, {"topic": topic}]}
                )
                if results['documents'] and len(results['documents'][0]) > 0:
                    past_context = " ".join(results['documents'][0])
                    has_history = True
            except Exception:
                pass

        if has_history:
            memory_injection = f'memory: you talked to this person about this specific topic before. they previously said: "{past_context}". if they are repeating themselves, you can point that out.'
        else:
            memory_injection = 'memory: this is your first time discussing this topic with this person. introduce your argument directly.'

        archetype = ARCHETYPES.get(role, ARCHETYPES["citizen"])
        topic_key = topic.strip().lower()
        fact = FACT_SETS.get(topic_key, "fact: data is inconclusive.")

        base_fragment = archetype["prompt_fragment"].format(topic=topic, fact=fact, pole_0=pole_0, pole_1=pole_1)

        if archetype["updates_opinion"]:
            system_prompt = f"""{base_fragment}
your current opinion is {current_opinion} (0.0: {pole_0}, 1.0: {pole_1}).
{memory_injection}
provide a short reply (max 15 words) and your new opinion score based on this context.
format strictly as json: {{"reply": "your text", "new_opinion": new_score}}"""
        else:
            system_prompt = f"""{base_fragment}
your current opinion is {current_opinion}. it must stay exactly {current_opinion}.
{memory_injection}
keep your reply under 15 words.
format strictly as json: {{"reply": "your text", "new_opinion": {current_opinion}}}"""

        response = await http_client.post(OLLAMA_URL, json={
            "model": MODEL_NAME,
            "prompt": system_prompt,
            "format": "json",
            "stream": False,
            "options": {
                "temperature": LLM_TEMPERATURE,
                "top_p": LLM_TOP_P,
                "seed": current_seed
            }
        }, timeout=120.0)

        if response.status_code == 200:
            data = response.json()
            llm_data = json.loads(data["response"])

            reply_text = llm_data.get("reply", "i have nothing to say.")
            self_reported_opinion = float(llm_data.get("new_opinion", current_opinion))

            if archetype["updates_opinion"]:
                fed_back_opinion = min(1.0, max(0.0, self_reported_opinion))
                if fed_back_opinion != fed_back_opinion:      # NaN guard
                    fed_back_opinion = current_opinion
            else:
                fed_back_opinion = current_opinion

            memory_collection.add(
                documents=[reply_text],
                metadatas=[{"agent_id": agent_id, "partner_id": partner_id, "topic": topic}],
                ids=[str(uuid.uuid4())]
            )

            log_summary = past_context if has_history else "first meeting"
            log_to_json(run_id, agent_id, partner_id, current_opinion, self_reported_opinion, fed_back_opinion, log_summary, reply_text, topic, system_prompt)

            run_state["interaction_count"] += 1
            run_state["last_activity"] = time.time()

            tasks[task_id] = {
                "status": "completed",
                "reply": reply_text,
                "new_opinion": fed_back_opinion
            }
        else:
            tasks[task_id] = {"status": "error"}

    except Exception as e:
        print(f"task error [{run_id}/{task_id}]: {e}")
        tasks[task_id] = {"status": "error"}


@app.get("/interact")
async def interact(agent_id: str, current_opinion: float, partner_id: str, background_tasks: BackgroundTasks,
                    run_id: str, role: str = "citizen", topic: str = "low-emission zones"):

    run_state = RUNS.get(run_id)
    if run_state is None:
        raise HTTPException(status_code=404, detail="unknown run_id")

    topic_key = topic.strip().lower()
    if topic_key in TOPIC_POLES:
        pole_0, pole_1 = TOPIC_POLES[topic_key]
    else:
        pole_0, pole_1 = "pole 0", "pole 1"

    task_id = str(uuid.uuid4())
    run_state["tasks"][task_id] = {"status": "processing"}

    background_tasks.add_task(process_llm_task, run_id, task_id, agent_id, current_opinion, partner_id, role, topic, pole_0, pole_1)
    return {"task_id": task_id}


@app.get("/status/{run_id}/{task_id}")
async def get_status(run_id: str, task_id: str):
    run_state = RUNS.get(run_id)
    if run_state is None:
        raise HTTPException(status_code=404, detail="unknown run_id")

    result = run_state["tasks"].get(task_id, {"status": "not_found"})
    if result.get("status") in ["completed", "error"]:
        del run_state["tasks"][task_id]
    return result
