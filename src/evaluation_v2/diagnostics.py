"""CPU graph diagnostics and source-bound audit sampling (not semantic labels)."""
from collections import Counter
import hashlib
import json
import random


def sample_graph_audit(index, summary_records, count=50, seed=42):
    """Uniform edge/claim samples, not support-weighted and not a recall estimate."""
    if type(count) is not int or count < 1:
        raise ValueError('count must be positive')
    rng = random.Random(seed)
    edges = sorted(index['edges'], key=lambda edge: edge['id'])
    relations = rng.sample(edges, min(count, len(edges)))
    claims, seen = [], 0
    for record in summary_records:
        if record['status'] != 'ok':
            continue
        for number, claim in enumerate(record.get('claims', []), 1):
            item = {'community_id': record['community_id'], 'claim_number': number,
                    'method': record.get('method', 'unknown'), **claim}
            seen += 1
            if len(claims) < count:
                claims.append(item)
            else:
                replace = rng.randrange(seen)
                if replace < count:
                    claims[replace] = item

    def provenance(support):
        chunk = index['chunks'][support['chunk_id']]
        quote = support['quote']
        start = support.get('start', chunk['text'].find(quote))
        end = support.get('end', start + len(quote))
        if (not quote or start < 0 or chunk['text'][start:end] != quote or
                support.get('source_document_id', chunk['source_document_id']) != chunk['source_document_id']):
            raise ValueError('Audit provenance quotation/offset/document mismatch')
        return {'chunk_id': support['chunk_id'], 'source_document_id': chunk['source_document_id'],
                'quote': quote, 'start': start, 'end': end, 'text': chunk['text'],
                'text_sha256': hashlib.sha256(chunk['text'].encode()).hexdigest(),
                **{k: chunk[k] for k in ('source_path', 'source_sha256') if k in chunk}}

    def bind(kind, number, statement, sources, identity):
        item = {'audit_id': f'{kind}_{number:03}', 'statement': statement,
                'provenance': sources, **identity,
                'review': {'label': 'needs_review', 'label_source': 'unreviewed',
                           'human_gate_passed': False, 'rationale': ''}}
        item['input_sha256'] = hashlib.sha256(json.dumps(item, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        return item

    relation_items = [bind('relation', i, {'source': index['nodes'][e['source']]['name'],
        'predicate': e['predicate'], 'target': index['nodes'][e['target']]['name']},
        [provenance(s) for s in e['supports']], {'edge_id': e['id']})
        for i, e in enumerate(relations, 1)]
    claim_items = [bind('summary', i, c['text'], [provenance(c)],
        {k: c[k] for k in ('community_id', 'claim_number', 'method')})
        for i, c in enumerate(claims, 1)]
    return {'seed': seed, 'requested_per_kind': count, 'relation_population': len(edges),
            'summary_claim_population': seen, 'relations': relation_items, 'summary_claims': claim_items,
            'sampling': 'uniform retained relations and uniform successful summary claims; seed42; sorted input records',
            'label_source': 'unreviewed', 'human_gate_passed': False,
            'limitations': ['Precision audit only; no recall estimate.',
                           'Quote/hash validation does not establish semantic entailment.']}


def graph_diagnostics(index, summary_records=(), extraction_records=()):
    """Degree is undirected unique-neighbor degree; components are weak components."""
    neighbors = {nid: set() for nid in index['nodes']}
    for edge in index['edges']:
        a, b = edge['source'], edge['target']
        if a not in neighbors or b not in neighbors or a == b:
            raise ValueError('Invalid graph edge endpoints')
        neighbors[a].add(b)
        neighbors[b].add(a)
    unseen, components = set(neighbors), []
    while unseen:
        first = unseen.pop()
        pending, size = [first], 0
        while pending:
            node = pending.pop()
            size += 1
            new = neighbors[node] & unseen
            unseen.difference_update(new)
            pending.extend(new)
        components.append(size)
    community_sizes = [len(c['node_ids']) for c in index['communities']]
    distribution = lambda values: {str(k): v for k, v in sorted(Counter(values).items())}
    methods, summary_status, claims, source_counts, input_source_counts = Counter(), Counter(), 0, Counter(), Counter()
    missing_summary_inputs = 0
    for record in summary_records:
        methods[record.get('method', 'unknown')] += 1
        summary_status[record['status']] += 1
        claims += len(record.get('claims', []))
        source_counts[len({c['chunk_id'] for c in record.get('claims', []) if 'chunk_id' in c})] += 1
        if 'supplied_evidence' in record:
            input_source_counts[len({e['chunk_id'] for e in record['supplied_evidence']})] += 1
        else:
            missing_summary_inputs += 1
    extraction = {'records': 0, 'status_counts': Counter(), 'accepted_entities': 0,
                  'accepted_relations': 0, 'rejected_entities': 0, 'rejected_relations': 0,
                  'rejection_reasons': Counter(), 'historical_rejected_attempts_available': False}
    for record in extraction_records:
        extraction['records'] += 1
        extraction['status_counts'][record['status']] += 1
        extraction['accepted_entities'] += len(record.get('entities', []))
        extraction['accepted_relations'] += len(record.get('relations', []))
        for item in record.get('rejected', []):
            if item['kind'] in ('entity', 'relation'):
                extraction['rejected_entities' if item['kind'] == 'entity' else 'rejected_relations'] += 1
            extraction['rejection_reasons'][item['reason']] += 1
    return {'nodes': len(neighbors), 'relations': len(index['edges']),
            'degree_definition': 'undirected unique neighbors; parallel predicates collapsed',
            'degree_distribution': distribution(map(len, neighbors.values())),
            'components': len(components), 'component_size_distribution': distribution(components),
            'communities': len(community_sizes), 'community_size_distribution': distribution(community_sizes),
            'singleton_communities': community_sizes.count(1),
            'singleton_community_fraction': community_sizes.count(1) / len(community_sizes) if community_sizes else None,
            'summary_methods': dict(methods), 'summary_status_counts': dict(summary_status),
            'summary_claims': claims,
            'summary_claim_source_chunk_count_distribution': {str(k): v for k, v in sorted(source_counts.items())},
            'summary_input_evidence_chunk_count_distribution': {str(k): v for k, v in sorted(input_source_counts.items())},
            'summary_input_evidence_records_missing': missing_summary_inputs,
            'extraction': extraction,
            'limitations': ['Structural counts and exact quotation checks do not establish semantic entailment.',
                            'Rejected counts describe retained final extraction records, not every historical attempt.',
                            'Graph sparsity and question-conditioned corpus limit generalization.']}
