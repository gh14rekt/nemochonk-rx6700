class ResponseCache:
    def __init__(self):
        self.values = {}

    def key(self, request):
        return (request['model'], request['request_id'], request['temperature'])

    def get(self, key):
        return self.values.get(key)

    def put(self, key, text):
        self.values[key] = text
