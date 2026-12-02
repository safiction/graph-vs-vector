"""Public behavior checks for v2 graph measurements."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from evaluation_v2.diagnostics import graph_diagnostics, sample_graph_audit


class GraphDiagnosticsTests(unittest.TestCase):
    def test_counts_unique_neighbors_and_weak_components_not_relation_multiplicity(self):
        index = {'nodes': {key: {'name': key} for key in 'abcd'},
                 'edges': [{'source': 'a', 'target': 'b'}, {'source': 'b', 'target': 'a'},
                           {'source': 'b', 'target': 'c'}],
                 'communities': [{'node_ids': ['a', 'b', 'c']}, {'node_ids': ['d']}],
                 'chunks': {}}
        actual = graph_diagnostics(index)
        self.assertEqual({key: actual.get(key) for key in ('nodes', 'relations', 'degree_distribution',
                          'component_size_distribution', 'community_size_distribution', 'singleton_communities')},
                         {'nodes': 4, 'relations': 3, 'degree_distribution': {'0': 1, '1': 2, '2': 1},
                          'component_size_distribution': {'1': 1, '3': 1},
                          'community_size_distribution': {'1': 1, '3': 1}, 'singleton_communities': 1})

    def test_counts_all_summary_methods_and_extraction_accept_reject_without_inventing_recall(self):
        actual = graph_diagnostics({'nodes': {}, 'edges': [], 'communities': [], 'chunks': {}},
            [{'status': 'ok', 'method': 'local_model_synthesis', 'claims': [{}, {}]},
             {'status': 'ok', 'method': 'extractive_singleton', 'claims': [{}]},
             {'status': 'ok', 'method': 'extractive_fallback', 'claims': [{}]}],
            [{'status': 'ok', 'entities': [{}, {}], 'relations': [{}],
              'rejected': [{'kind': 'relation', 'reason': 'unsupported'}]}])
        self.assertEqual((actual.get('summary_methods'), actual.get('extraction')),
            ({'local_model_synthesis': 1, 'extractive_singleton': 1, 'extractive_fallback': 1},
             {'records': 1, 'status_counts': {'ok': 1}, 'accepted_entities': 2, 'accepted_relations': 1,
              'rejected_entities': 0, 'rejected_relations': 1,
              'rejection_reasons': {'unsupported': 1}, 'historical_rejected_attempts_available': False}))

    def test_samples_exactly_fifty_relations_and_claims_with_bound_source_not_fake_semantic_labels(self):
        support = {'chunk_id': 'c', 'source_document_id': 'd', 'quote': 'A helps B.', 'start': 0, 'end': 10}
        index = {'nodes': {'a': {'name': 'A'}, 'b': {'name': 'B'}},
                 'edges': [{'id': f'e{i:03}', 'source': 'a', 'target': 'b', 'predicate': 'helps',
                            'supports': [support]} for i in range(60)],
                 'chunks': {'c': {'text': 'A helps B.', 'source_document_id': 'd',
                                  'source_path': 'fixture', 'source_sha256': 'frozen'}}}
        summaries = [{'community_id': f'co{i:03}', 'status': 'ok', 'method': 'local_model_synthesis',
                      'claims': [{'text': 'A supports B.', 'chunk_id': 'c', 'quote': 'A helps B.'}]} for i in range(60)]
        actual = sample_graph_audit(index, iter(summaries))
        observed = (len(actual['relations']), len(actual['summary_claims']))
        if actual['relations'] and actual['summary_claims']:
            observed += (actual['relations'][0]['provenance'][0]['text'],
                         actual['summary_claims'][0]['review']['label_source'],
                         actual == sample_graph_audit(index, iter(summaries)))
        self.assertEqual(observed, (50, 50, 'A helps B.', 'unreviewed', True))

    def test_summary_claim_sources_are_not_confused_with_full_summary_input_evidence(self):
        actual = graph_diagnostics({'nodes': {}, 'edges': [], 'communities': [], 'chunks': {}},
            [{'status': 'ok', 'method': 'local_model_synthesis',
              'claims': [{'chunk_id': 'a'}],
              'supplied_evidence': [{'chunk_id': 'a'}, {'chunk_id': 'b'}]}])
        self.assertEqual((actual.get('summary_claim_source_chunk_count_distribution'),
                          actual.get('summary_input_evidence_chunk_count_distribution')),
                         ({'1': 1}, {'2': 1}))


if __name__ == '__main__':
    unittest.main()
