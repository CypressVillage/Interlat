"""Native SGLang HTTP client for the Step 0 Receiver."""
import requests

from eval.turns import ACTION, action_turn


ACTION_STOP = '(?m)' + ACTION.pattern + r'[\r\n]'
SERVER_FIELDS = ('version', 'model_path', 'tokenizer_path', 'dtype', 'quantization',
    'weight_version', 'attention_backend', 'sampling_backend', 'kv_cache_dtype',
    'context_length', 'allow_auto_truncate', 'enable_deterministic_inference',
    'speculative_algorithm')


class SGLangError(RuntimeError):
    """The service could not produce a valid turn; do not save the episode."""


class SGLangReceiver:
    def __init__(self, base_url, checkpoint, dtype):
        self.base_url = base_url.rstrip('/')
        info = self._request('GET', '/server_info')
        if (not info.get('version') or info.get('model_path') != str(checkpoint)
                or info.get('tokenizer_path') != str(checkpoint)):
            raise SGLangError('SGLang must serve the same absolute --receiver-checkpoint path for model and tokenizer')
        if (info.get('dtype') != dtype or info.get('quantization') is not None
                or info.get('allow_auto_truncate') or info.get('skip_tokenizer_init')):
            raise SGLangError('SGLang must use the configured dtype without quantization, auto-truncation or tokenizer skipping')
        self.provenance = {'engine': 'sglang', 'url': self.base_url,
            **{key: info.get(key) for key in SERVER_FIELDS}}

    def _request(self, method, path, **kwargs):
        try:
            response = requests.request(method, self.base_url + path, timeout=(5, 180), **kwargs)
            response.raise_for_status()
            result = response.json()
        except (requests.RequestException, ValueError) as error:
            raise SGLangError(f'SGLang {path} request failed: {error}') from error
        if not isinstance(result, dict):
            raise SGLangError(f'SGLang {path} returned an invalid response')
        return result

    def generate(self, tok, history, settings, eos, *, repetition_penalty=1.0):
        ids = tok.apply_chat_template(history, tokenize=True, return_dict=False, add_generation_prompt=True)
        limit = settings['max_new_tokens']
        params = {'temperature': 0, 'top_p': 1.0, 'top_k': 1, 'max_new_tokens': limit,
            'min_new_tokens': 0, 'repetition_penalty': repetition_penalty, 'frequency_penalty': 0.0,
            'presence_penalty': 0.0, 'sampling_seed': settings['seed'],
            'stop_token_ids': eos, 'stop_regex': ACTION_STOP, 'no_stop_trim': True}
        result = self._request('POST', '/generate', json={'input_ids': ids, 'sampling_params': params})
        tokens = result.get('output_ids')
        meta = result.get('meta_info') or {}
        finish = meta.get('finish_reason') or {}
        if (not isinstance(tokens, list) or not tokens or not all(type(x) is int for x in tokens)
                or len(tokens) > limit or meta.get('completion_tokens') != len(tokens)
                or meta.get('prompt_tokens') != len(ids)):
            raise SGLangError('SGLang returned inconsistent input/output token counts')
        raw = tok.decode(tokens, skip_special_tokens=True)
        ended = tokens[-1] in eos
        if finish.get('type') not in ('stop', 'length'):
            raise SGLangError(f'unexpected SGLang finish reason: {finish!r}')
        try:
            completed_line = action_turn(raw) is not None
        except ValueError:
            completed_line = True  # The protocol also stops on a completed empty Action line.
        if ended:
            reason = 'eos'
        elif completed_line and (finish.get('matched') == ACTION_STOP
                or (finish.get('type') == 'length' and len(tokens) == limit)):
            reason = 'action_line'
        elif finish.get('type') == 'length' and len(tokens) == limit:
            reason = 'max_tokens'
        else:
            raise SGLangError(f'SGLang stopped without EOS or a complete Action line: {finish!r}')
        return {'raw_output': raw, 'token_ids': tokens, 'input_ids': ids,
            'ended_eos': ended, 'generated_tokens': len(tokens), 'stop_reason': reason,
            'engine_finish_reason': finish}
