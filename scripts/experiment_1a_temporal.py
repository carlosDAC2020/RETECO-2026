"""Measure the headroom of saved top 100 rankings and test an explicit-year boost."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from html import unescape
import json
from pathlib import Path
import re
from statistics import mean

from experiment_1a_rrf import measure, read_qrels, read_trec
from experiment_1a_weighted_rrf import source


DOMAINS = ('economics', 'history')
BOOSTS = (0, 0.005, 0.01, 0.02, 0.04, 0.08)
YEAR = re.compile(r'(?<![\w.])(?:1\d{3}|20\d{2})(?!\w|\.\d)(?!\s*(?:BCE|BC|B\.C\.)\b)', re.I)
WORD = re.compile(r'[a-z]{3,}')
TAG = re.compile(r'<[^>\n]{1,1000}>')
URL = re.compile(r'https?://\S+')
PUBLICATION = re.compile(r'\b(?:published|posted|updated|copyright|retrieved|accessed|last edited)(?:\s+\w+){0,4}\s*[,:(–-]?\s*$', re.I)
STOP = set('about after also and are before between can change could did does during each for from had has have how into its more most much other over same than that the their them then there these they this those through time under until was were what when where which while who why will with would year years'.split())


def clean(text):
    return URL.sub(' ', TAG.sub(' ', unescape(text)))


def words(text):
    return set(WORD.findall(text.lower())) - STOP


def query_features(text):
    lines = clean(text).strip().splitlines()
    question = lines[0].split('?', 1)[0] if lines else ''
    return {m.group() for m in YEAR.finditer(question)}, words(question)


def document_support(text, requests):
    """Return the years supported by each query's local lexical context."""
    result = defaultdict(set)
    text = clean(text)
    for match in YEAR.finditer(text):
        year = match.group()
        if year not in requests:
            continue
        before = text[max(0, match.start()-110):match.start()]
        if PUBLICATION.search(before):
            continue
        after = text[match.end():match.end()+110]
        local = words(before + ' ' + after)
        for query, terms in requests[year]:
            if len(local & terms) >= 2:
                result[query].add(year)
    return result


def load_domain(data, domain, split):
    directory = data / 'track1_tempo' / domain
    _, path = source(domain, '512_64', split)
    rankings = read_trec(path)
    qrels = read_qrels(directory / f'qrels_{split}.txt')
    with (directory / f'examples_{split}.jsonl').open(encoding='utf-8') as handle:
        features = {row['id']: query_features(row['query']) for row in map(json.loads, handle)}
    if set(rankings) != set(qrels) or set(rankings) != set(features):
        raise ValueError(f'Inconsistent query IDs for {domain}/{split}')
    requests = defaultdict(lambda: defaultdict(list))
    for query, ranking in rankings.items():
        anchors, terms = features[query]
        if len(terms) < 2:
            continue
        for doc, _ in ranking:
            for year in anchors:
                requests[doc][year].append((query, terms))
    support = defaultdict(dict)
    remaining = set(requests)
    if remaining:
        with (directory / 'documents.jsonl').open(encoding='utf-8') as handle:
            for line in handle:
                row = json.loads(line)
                doc = row['id']
                if doc in remaining:
                    remaining.remove(doc)
                    for query, years in document_support(row['content'], requests[doc]).items():
                        support[query][doc] = years
                    if not remaining:
                        break
    if remaining:
        raise ValueError(f'{len(remaining)} candidates absent from {domain} corpus')
    return rankings, qrels, features, support


def evaluate(inputs, boost):
    rankings, qrels, features, support = inputs
    scores = {}
    outcomes = Counter()
    cases = {}
    for query, ranking in rankings.items():
        anchors, _ = features[query]
        signals = support.get(query, {})
        gold = {doc for doc, rel in qrels[query].items() if rel > 0}
        scores[query] = {doc: score + boost * len(signals.get(doc, ())) / max(1, len(anchors)) for doc, score in ranking}
        top10 = sorted(scores[query], key=lambda doc: (scores[query][doc], doc), reverse=True)[:10]
        found = gold & scores[query].keys()
        hits = gold & set(top10)
        outcomes['no_gold_top100'] += not found
        outcomes['gold_top100_but_none_top10'] += bool(found and not hits)
        outcomes['all_gold_top100'] += bool(gold and found == gold)
        outcomes['explicit_year_queries'] += bool(anchors)
        outcomes['candidate_with_year_signal'] += bool(signals)
        covered = set().union(*(signals.get(doc, set()) for doc in top10))
        if len(anchors) >= 2:
            outcomes['multiple_year_queries'] += 1
            outcomes['all_years_top10_lexical'] += covered == anchors
        cases[query] = {'years': sorted(anchors), 'years_top10_lexical': sorted(covered), 'gold_count': len(gold), 'gold_top100': len(found), 'gold_top10': len(hits)}
    metrics = measure(qrels, scores)
    return metrics, dict(outcomes), cases, scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('/data/reteco_v1_1'))
    args = parser.parse_args()
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    out = Path('runs/experiments/task_1a/runs') / f'temporal-years-{stamp}'
    out.mkdir(parents=True)
    train = {}
    for domain in DOMAINS:
        inputs = load_domain(args.data, domain, 'train')
        train[domain] = {}
        for boost in BOOSTS:
            metrics, diagnostics, cases, _ = evaluate(inputs, boost)
            train[domain][str(boost)] = {'metrics': metrics, 'diagnostics': diagnostics, 'cases': cases}
        print(f'{domain} train evaluated', flush=True)
    chosen = max(BOOSTS, key=lambda weight: (mean(train[d][str(weight)]['metrics']['ndcg_cut_10'] for d in DOMAINS), -weight))
    dev = {}
    for domain in DOMAINS:
        inputs = load_domain(args.data, domain, 'dev')
        dev[domain] = {}
        for label, boost in (('original', 0), ('selected', chosen)):
            metrics, diagnostics, cases, scores = evaluate(inputs, boost)
            dev[domain][label] = {'metrics': metrics, 'diagnostics': diagnostics, 'cases': cases}
            if label == 'selected':
                with (out / f'{domain}_dev.trec').open('w', encoding='utf-8') as handle:
                    for query, docs in scores.items():
                        for rank, (doc, score) in enumerate(sorted(docs.items(), key=lambda item: (item[1], item[0]), reverse=True), 1):
                            handle.write(f'{query} Q0 {doc} {rank} {score:.17g} temporal_years\n')
    result = {'dataset': 'v1.1', 'input': 'EmbeddingGemma 300M 512/64 head, top 100', 'boost_grid': BOOSTS, 'selected_boost': chosen, 'selection': 'macro nDCG@10 in train, lowest boost on ties', 'train': train, 'dev': dev}
    (out / 'summary.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(f'Results: {out}', flush=True)


if __name__ == '__main__':
    main()
