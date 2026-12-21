from cache import ResponseCache

cache = ResponseCache()


def complete(request):
    request = dict(request, messages=[text.rstrip() for text in request['messages']])
    key = cache.key(request)
    found = cache.get(key)
    if found is not None:
        return {'hit': True, 'text': found}
    text = '|'.join(request['messages'])
    cache.put(key, text)
    return {'hit': False, 'text': text}
