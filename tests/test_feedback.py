"""Regressão da interface de feedback, sem exigir Ollama ou modelos instalados."""
import copy
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import qwen_backend as backend


class Response:
    status_code = 200

    def __init__(self, data=None, chunks=()):
        self.data, self.chunks = data, chunks

    def json(self):
        return self.data

    def raise_for_status(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def iter_lines(self):
        for chunk in self.chunks:
            yield json.dumps(chunk).encode()


class FeedbackTest(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.mode = 'success'
        self.online = True
        self.approve_revision = True
        self.evaluations = []
        self.get_patch = patch('requests.get', side_effect=self.get)
        self.post_patch = patch('requests.post', side_effect=self.post)
        self.get_patch.start()
        self.post_patch.start()
        self.addCleanup(self.get_patch.stop)
        self.addCleanup(self.post_patch.stop)
        self.app = AppTest.from_file(str(ROOT / 'app.py'), default_timeout=15).run()
        self.app.radio(key='origem_modelo').set_value('poeta-teste:latest').run()
        self.assertFalse(self.app.exception)

    def get(self, url, **kwargs):
        if not self.online:
            raise requests.ConnectionError('offline')
        return Response({'models': [{'name': name, 'size': 10} for name in
                                    ('poeta-teste:latest', 'poeta-outro:latest')]})

    def post(self, url, **kwargs):
        if url.endswith('/api/show'):
            return Response({'system': 'Escreva poemas em português seguindo este perfil:\nEstrutura do Poema: Verso Livre'})
        self.assertTrue(url.endswith('/api/chat'))
        is_revision = 'chave versos' in kwargs['json']['messages'][0]['content']
        if kwargs['json'].get('format') and not is_revision:
            self.evaluations.append(copy.deepcopy(kwargs['json']))
            result = {'atende_feedback': self.approve_revision, 'mantem_requisitos': True,
                      'motivo': 'O desfecho continua pessimista.'}
            return Response(chunks=[{'message': {'content': json.dumps(result)}}, {'done': True}])
        self.calls.append(copy.deepcopy(kwargs['json']))
        if self.mode == 'connection':
            raise requests.ConnectionError('offline')
        if self.mode == 'error':
            return Response(chunks=[{'error': 'Modelo indisponível'}])
        if self.mode == 'empty':
            return Response(chunks=[{'done': True}])
        poemas = ['O sol ilumina o mar.\nAs ondas abraçam a areia.\nA espuma colore a manhã.\nO pescador canta na aldeia.',
                  'Na noite um barco se perde.\nA lua desperta saudades.\nUma estrela abre caminhos.\nO porto recebe amizades.',
                  'Meus olhos procuram abrigo.\nA brisa anuncia um recomeço.\nMeu peito descansa contigo.\nDas sombras afinal me despeço.']
        content = poemas[(len(self.calls) - 1) % len(poemas)]
        if is_revision:
            content = json.dumps({'versos': content.splitlines()})
        chunks = [{'message': {'content': content}}]
        if self.mode != 'interrupted':
            chunks.append({'done': True})
        return Response(chunks=chunks)

    def history(self):
        return self.app.session_state['conversas_poetas']['poeta-teste:latest']

    def generate(self):
        self.app.chat_input[0].set_value('Escreva sobre o mar em quatro versos.').run()
        self.assertFalse(self.app.exception)
        self.assertFalse(self.app.error, [e.value for e in self.app.error])

    def improve(self, label):
        self.app.button(key=f'melhoria_poeta-teste:latest_{label}').click().run()
        self.assertFalse(self.app.exception)

    def test_buttons_and_successive_revisions(self):
        self.assertFalse([b for b in self.app.button if b.label in backend.MELHORIAS_POEMA])
        self.generate()
        for index, label in enumerate(backend.MELHORIAS_POEMA, start=2):
            previous = self.history()[-1]['content']
            self.improve(label)
            self.assertEqual(len(self.calls), index, 'Um clique deve gerar apenas uma chamada')
            self.assertEqual(len(self.history()), index * 2)
            sent = self.calls[-1]['messages']
            self.assertIn('Escreva sobre o mar em quatro versos.', sent[1]['content'])
            self.assertEqual(len(sent), 2)
            self.assertEqual(sent[0]['role'], 'system')
            self.assertIn('Verso Livre', sent[0]['content'])
            self.assertFalse(any(m['role'] == 'assistant' for m in sent))
            self.assertIn(previous, sent[-1]['content'])
            self.assertIn(backend.MELHORIAS_POEMA[label], sent[-1]['content'])
            self.assertTrue(all(set(m) == {'role', 'content'} for m in sent))
            self.assertFalse(self.app.error)
        self.app.run()
        self.assertEqual(len(self.calls), 6, 'Rerenderizar não deve repetir a geração')

    def test_different_but_unhelpful_revision_is_not_saved(self):
        self.generate()
        original = copy.deepcopy(self.history())
        self.approve_revision = False
        self.improve('Final mais otimista')
        self.assertEqual(self.history(), original)
        self.assertEqual(len(self.calls), 3)
        self.assertEqual(len(self.evaluations), 2)
        self.assertTrue(self.app.error)
        self.assertIn('não aplicou', self.app.error[0].value)

    def test_new_request_and_old_poem_revision_keep_their_own_context(self):
        self.generate()
        first = self.history()[-1]
        self.improve('Mais emoção')
        self.app.chat_input[0].set_value('Escreva sobre uma floresta.').run()
        self.assertEqual(self.history()[-1]['ajustes'], [])
        self.assertEqual(self.history()[-1]['pedido_original'], 'Escreva sobre uma floresta.')
        for criterion in ('criatividade', 'coerencia', 'adequacao_estilo'):
            self.app.selectbox(key=f"nota_{first['id']}_{criterion}").set_value(2)
        self.app.button(key=f"FormSubmitter:avaliacao_{first['id']}-Salvar e revisar poema").click().run()
        self.assertFalse(self.app.exception)
        self.assertEqual(self.history()[-1]['pedido_original'], 'Escreva sobre o mar em quatro versos.')
        self.assertNotIn('floresta', str(self.calls[-1]['messages']))

    def test_ratings_are_explicit_editable_and_bound_to_each_poem(self):
        self.generate()
        poem = self.history()[-1]
        identifier = poem['id']

        def save():
            self.app.button(key=f"FormSubmitter:avaliacao_{identifier}-Salvar e revisar poema").click().run()
            self.assertFalse(self.app.exception)

        save()
        self.assertNotIn('avaliacao', self.history()[-1])
        self.assertTrue(self.app.warning)
        for criterion, score in [('criatividade', 5), ('coerencia', 4), ('adequacao_estilo', 2)]:
            self.app.selectbox(key=f'nota_{identifier}_{criterion}').set_value(score)
        save()
        self.assertEqual(self.history()[1]['avaliacao'], {
            'criatividade': 5, 'coerencia': 4, 'adequacao_estilo': 2})
        self.assertEqual(len(self.calls), 2)
        self.app.radio(key='origem_modelo').set_value('poeta-outro:latest').run()
        self.app.radio(key='origem_modelo').set_value('poeta-teste:latest').run()
        self.assertEqual(self.app.selectbox(key=f'nota_{identifier}_criatividade').value, 5)
        self.app.selectbox(key=f'nota_{identifier}_criatividade').set_value(3)
        save()
        self.assertEqual(self.history()[1]['avaliacao']['criatividade'], 3)
        self.app.button(key=f'aplicar_{identifier}').click().run()
        self.assertFalse(self.app.exception)
        self.assertEqual(len(self.calls), 5)  # A primeira tentativa copiou o poema original.
        self.assertIn('Adequação ao estilo solicitado: 2/5. Prioridade alta', self.calls[-1]['messages'][-1]['content'])
        self.assertNotIn('avaliacao', self.history()[-1])
        self.improve('Mais emoção')
        self.assertNotIn('avaliacao', self.history()[-1])
        self.assertEqual(self.history()[1]['avaliacao']['criatividade'], 3)
        self.assertTrue(all(set(m) == {'role', 'content'} for m in self.calls[-1]['messages']))
        next(b for b in self.app.button if b.label == '🗑️ Limpar Conversa').click().run()
        self.generate()
        self.assertNotIn('avaliacao', self.history()[-1])
        self.assertNotEqual(self.history()[-1]['id'], identifier)

    def test_failed_revision_preserves_history_and_can_retry(self):
        self.generate()
        original = copy.deepcopy(self.history())
        for mode in ('connection', 'error', 'empty', 'interrupted'):
            with self.subTest(mode=mode):
                self.mode = mode
                self.improve('Mais emoção')
                self.assertEqual(self.history(), original)
                self.assertTrue(self.app.error)
        self.mode = 'success'
        self.improve('Mais emoção')
        self.assertEqual(len(self.history()), 4)
        self.assertFalse(self.app.error)

    def test_poets_are_isolated_and_clear_removes_buttons(self):
        self.generate()
        self.improve('Melhorar rimas')
        self.app.radio(key='origem_modelo').set_value('poeta-outro:latest').run()
        self.assertFalse([b for b in self.app.button if b.label in backend.MELHORIAS_POEMA])
        self.app.radio(key='origem_modelo').set_value('poeta-teste:latest').run()
        self.assertEqual(len(self.history()), 4)
        next(b for b in self.app.button if b.label == '🗑️ Limpar Conversa').click().run()
        self.assertEqual(self.history(), [])
        self.assertFalse([b for b in self.app.button if b.label in backend.MELHORIAS_POEMA])


class RevisionTest(unittest.TestCase):
    def test_structured_poem_preserves_line_breaks_and_rejects_bad_types(self):
        with patch.object(backend, 'stream_chat', return_value=iter(['{"versos": ["Lua\\nMar", "", "Vento"]}'])) as stream:
            self.assertEqual(backend.gerar_candidato_revisao('poeta', [], ''), 'Lua\nMar\n\nVento')
            self.assertIn('versos', stream.call_args.kwargs['json_schema']['properties'])
        with patch.object(backend, 'stream_chat', return_value=iter(['{"versos": [123]}'])):
            with self.assertRaises(ValueError):
                backend.gerar_candidato_revisao('poeta', [], '')

    def test_explicit_line_count_is_enforced_before_semantic_judgment(self):
        with patch.object(backend, 'avaliar_revisao', return_value=(True, 'Aplicado')) as judge, patch.object(backend, 'gerar_candidato_revisao', side_effect=['Um verso só', 'A lua nasce\nO vento canta\nO barco dança\nA vida encanta']) as stream:
            result = backend.revisar_poema('poeta', [{'role': 'user', 'content': 'Escreva quatro versos.'}], 'Antes\nDa\nNova\nVersão')
            self.assertEqual(len(result.splitlines()), 4)
            self.assertEqual(judge.call_count, 1)
            self.assertIn('exige 4 versos', stream.call_args.kwargs['messages'][-1]['content'])

    def test_semantic_rejection_retries_with_reason(self):
        with patch.object(backend, 'avaliar_revisao', side_effect=[(False, 'Ainda termina sem esperança.'), (True, 'Aplicado')]), patch.object(backend, 'gerar_candidato_revisao', side_effect=['A noite me devora.', 'O amanhecer me traz esperança.']) as stream:
            result = backend.revisar_poema('poeta', [{'role': 'user', 'content': 'Final otimista'}], 'Sinto dor sem fim.')
            self.assertEqual(result, 'O amanhecer me traz esperança.')
            self.assertIn('Ainda termina sem esperança.', stream.call_args.kwargs['messages'][-1]['content'])

    def test_invalid_verdict_fails_closed(self):
        for reply in ('texto inválido', '{}', 'null', '{"atende_feedback": "true", "mantem_requisitos": true}'):
            with self.subTest(reply=reply), patch.object(backend, 'stream_chat', return_value=iter([reply])):
                try:
                    approved, _ = backend.avaliar_revisao('poeta', 'antes', 'depois', 'feedback', 'perfil')
                except ValueError:
                    continue
                self.assertFalse(approved)

    def test_truncated_response_is_rejected(self):
        response = Response(chunks=[{'message': {'content': 'Texto incompleto'}}, {'done': True, 'done_reason': 'length'}])
        with patch('requests.post', return_value=response), self.assertRaisesRegex(RuntimeError, 'limite'):
            ''.join(backend.stream_chat('poeta', [], {}, raise_errors=True))

    def test_retry_copy_then_accept_changed_poem(self):
        with patch.object(backend, 'avaliar_revisao', return_value=(True, 'Aplicado')), patch.object(backend, 'gerar_candidato_revisao', side_effect=['O SOL!', 'A lua nasce.']) as stream:
            result = backend.revisar_poema('poeta', [{'role': 'user', 'content': 'Mais emoção'}], 'O sol.')
            self.assertEqual(result, 'A lua nasce.')
            self.assertEqual(stream.call_count, 2)
            self.assertIn('rejeitada', stream.call_args.kwargs['messages'][-1]['content'])

    def test_tiny_changes_and_appended_comment_are_rejected(self):
        poem = 'E sei que minha dor não terá fim.'
        self.assertFalse(backend.houve_mudanca_relevante(poem, 'E sei que sua dor não terá fim.'))
        self.assertFalse(backend.houve_mudanca_relevante(poem, poem + '\nAgora o poema está melhor.'))
        self.assertTrue(backend.houve_mudanca_relevante(poem, 'Amanhã encontro forças para recomeçar.'))

    def test_repeated_copy_is_rejected(self):
        with patch.object(backend, 'gerar_candidato_revisao', return_value='O sol.') as stream:
            with self.assertRaisesRegex(ValueError, 'duas tentativas'):
                backend.revisar_poema('poeta', [], 'O sol.')
            self.assertEqual(stream.call_count, 2)


if __name__ == '__main__':
    unittest.main(verbosity=2)
