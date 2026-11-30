# run_pipeline.py
"""
Batch runner: scan -> measure -> classify -> check -> score -> save, for every
unprocessed call folder under --batch_dir. Writes outputs/batch_report.jsonl
(read by the dashboard) and outputs/review_queue_summary.json.

    python run_pipeline.py --batch_dir ./calls
"""
import argparse
import logging
import sys
from pathlib import Path
from typing import Any, Dict

from dotenv import load_dotenv

from audio_parser import StereoAudioAnalyzer
from batch_scanner import BatchIngestionScanner
from checks import CallChecksEngine
from classifier import CallStoryClassifier
from data_ingestion import CallRecordSchema
from metrics_extractor import CallMetricsExtractor
from review_queue import ReviewQueueManager
from scorer import CallScorer
from sentiment_analyzer import AudioSentimentAnalyzer
from sink import JSONLSink

logger = logging.getLogger("EntropyPipeline")


def build_tracking_id(folder: Path, record: CallRecordSchema) -> str:
    """`{folder}_{to_number}_{customer name}`, e.g. call_01_cust_064_Vinayak."""
    parts = [folder.name]
    if record.to_number:
        parts.append(record.to_number)
    name = record.meta.name if record.meta else None
    if name:
        parts.append(name.replace(" ", "_"))
    return "_".join(parts)


def process_call(folder: Path, record: CallRecordSchema) -> Dict[str, Any]:
    """Runs every per-call step and returns the enriched record the dashboard reads."""
    # Measure
    metrics = CallMetricsExtractor(record)
    summary = metrics.extract_operational_summary()
    costs = metrics.calculate_costs()
    wav_path = folder / "recording.wav"
    audio = StereoAudioAnalyzer(wav_path).analyze(record)

    # Classify, judge sentiment from the recording, check, score
    story = CallStoryClassifier(record, audio).classify()
    sentiment = AudioSentimentAnalyzer(wav_path, audio, story).analyze()
    checks = CallChecksEngine(record, audio, sentiment=sentiment).run_all_checks()
    score = CallScorer(checks, story).calculate_score()

    return {
        "tracking_id": build_tracking_id(folder, record),
        "folder_name": folder.name,
        "call_id": record.call_id,
        "story": story,
        "observability": {
            **summary,
            **costs,
            **audio,
            "call_story": story,
            "sentiment": sentiment,
        },
        "evals": {
            "checks": [c.model_dump(mode="json") for c in checks],
            "score_report": score.model_dump(mode="json"),
        },
        "messages": [m.model_dump(mode="json") for m in (record.messages or [])],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Process call folders into the ENTROPY batch report.")
    parser.add_argument("--batch_dir", default="./calls", help="Folder holding one sub-folder per call")
    parser.add_argument("--output", default="outputs/batch_report.jsonl", help="JSONL report to append to")
    parser.add_argument("--state_file", default="processed_calls.json", help="Tracks call_ids already processed")
    parser.add_argument("--limit", type=int, default=None, help="Process at most this many new calls")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    load_dotenv()  # GEMINI_API_KEY for the AI judge

    if not Path(args.batch_dir).is_dir():
        logger.error(f"Batch directory {args.batch_dir} does not exist.")
        return 1

    scanner = BatchIngestionScanner(args.batch_dir, state_file=args.state_file)
    sink = JSONLSink(args.output)

    done, failed = 0, 0
    for folder, record in scanner.scan_folders():
        if args.limit is not None and done + failed >= args.limit:
            break
        try:
            enriched = process_call(folder, record)
        except Exception:
            failed += 1
            logger.exception(f"Failed to process {folder.name}; it will be retried on the next run.")
            continue

        sink.write_record(enriched)
        scanner.mark_processed(record.call_id)
        done += 1
        score = enriched["evals"]["score_report"]
        logger.info(
            f"{folder.name}: story={enriched['story']} "
            f"sentiment={enriched['observability']['sentiment'].get('customer_sentiment', 'n/a')} "
            f"score={score['final_score']} "
            f"review={'yes' if score['review_required'] else 'no'}"
        )

    flagged = ReviewQueueManager(args.output).generate_audit_summary(
        str(Path(args.output).parent / "review_queue_summary.json")
    )
    logger.info(f"Processed {done} call(s), {failed} failed. {flagged} call(s) in the review queue.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
