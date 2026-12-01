#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Asynchronous calls to an OpenAI-compatible judge endpoint, and verdict parsing.
"""
import asyncio
import re
import time

import aiohttp

def parse_response(text):
    # 'A' | 'B' | 'TIE' | 'UNPARSED'. UNPARSED stays separate from TIE on purpose:
    # a verdict we could not read is not a judgement of equality.
    text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL).strip()
    lines = [l.strip() for l in text.strip().split('\n') if l.strip()]
    if lines:
        last = re.sub(r'[*_`\s]+', '', lines[-1].upper())
        last = last.replace('"', '').replace(chr(39), '').rstrip('.):,;!-')
        if last in ('A', 'OUTPUTA', 'OPTIONA', 'ANSWERA'): return 'A'
        if last in ('B', 'OUTPUTB', 'OPTIONB', 'ANSWERB'): return 'B'
        if last == 'TIE' or last.endswith('TIE'): return 'TIE'
    up = text.upper()
    at, v = max([(up.rfind('"A"'), 'A'), (up.rfind('"B"'), 'B'), (up.rfind('"TIE"'), 'TIE')])
    return v if at >= 0 else 'UNPARSED'


async def call_judge(session, semaphore, model, prompt, idx, base_url):
    async with semaphore:
        # The judge answers directly with A, B or TIE, with thinking disabled.
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 32,
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        try:
            async with session.post(f"{base_url}/chat/completions", json=payload, timeout=aiohttp.ClientTimeout(total=120)) as resp:
                data = await resp.json()
                if 'error' in data:
                    return (idx, 'ERROR', f"API error: {str(data['error'])[:100]}")
                text = data['choices'][0]['message']['content']
                verdict = parse_response(text)
                debug = None
                if idx < 5 or verdict == 'TIE':
                    debug = f"VERDICT={verdict} | RESPONSE={text[-200:]}"
                if idx < 2:
                    debug = f"VERDICT={verdict} | FULL_PROMPT={prompt[:500]}... | FULL_RESPONSE={text}"
                return (idx, verdict, debug, text)
        except Exception as e:
            return (idx, 'ERROR', f"exception: {str(e)[:100]}")


# A dead vLLM engine fails every request, so a sustained run of errors means the endpoint is gone
# rather than flaky. Checked only after a minimum sample so a brief blip cannot trip it.
ABORT_MIN_SAMPLE = 200
ABORT_ERROR_RATE = 0.5


async def run_evaluation(records, prompt_builder, base_url, model, concurrency):
    """Judge every record. Returns (results, unparsed).

    ``results[i]`` is 'A', 'B', 'TIE', 'UNPARSED' or 'ERROR', or None when the run aborted
    before record i was judged.
    """
    async with aiohttp.ClientSession() as session:
        semaphore = asyncio.Semaphore(concurrency)
        tasks = []
        for i, record in enumerate(records):
            prompt = prompt_builder(record)
            tasks.append(asyncio.create_task(
                call_judge(session, semaphore, model, prompt, i, base_url)))

        print(f"Dispatching {len(tasks)} requests (concurrency={concurrency})...")
        start = time.time()

        completed = 0
        results = [None] * len(records)
        debug_logs = []
        unparsed = []
        errors = 0

        for coro in asyncio.as_completed(tasks):
            result = await coro
            idx = result[0]
            answer = result[1]
            debug_text = result[2] if len(result) > 2 else None
            raw_text = result[3] if len(result) > 3 else None
            if answer == 'UNPARSED':
                unparsed.append((idx, raw_text))
            results[idx] = answer
            if answer == 'ERROR':
                errors += 1
            completed_so_far = completed + 1
            if (completed_so_far >= ABORT_MIN_SAMPLE
                    and errors / completed_so_far >= ABORT_ERROR_RATE):
                print(f"\n  ABORTING: {errors}/{completed_so_far} requests failed "
                      f"({100*errors/completed_so_far:.0f}%). The judge endpoint is not "
                      f"answering; check it is up and not sharing GPUs with a training run.")
                print(f"  Verdicts collected so far are kept; re-run with --resume to continue.")
                for t in tasks:
                    t.cancel()
                # Wait for the cancellations to land before the session closes under them.
                await asyncio.gather(*tasks, return_exceptions=True)
                break
            if debug_text is not None:
                debug_logs.append((idx, answer, debug_text))
            completed += 1
            if completed % 500 == 0 or completed == len(tasks):
                elapsed = time.time() - start
                rate = completed / elapsed
                eta = (len(tasks) - completed) / rate if rate > 0 else 0
                print(f"  [{completed}/{len(tasks)}] {elapsed:.0f}s, {rate:.1f} req/s, ETA {eta:.0f}s, errors={errors}")

        elapsed = time.time() - start
        print(f"\nDone in {elapsed:.1f}s ({len(tasks)/elapsed:.1f} req/s, {errors} errors)")

        # Dump debug logs
        if debug_logs:
            print(f"\n=== Debug samples ({len(debug_logs)} logged) ===")
            for idx, answer, text in sorted(debug_logs)[:20]:
                print(f"  [idx={idx}] verdict={answer} | ...{text[-150:]}")

        return results, unparsed
