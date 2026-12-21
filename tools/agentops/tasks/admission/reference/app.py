def solve(request):
    cap, slots = request['capacity'], request['max_running']
    if type(cap) is not int or cap <= 0 or type(slots) is not int or slots <= 0:
        raise ValueError('configuration')
    running, waiting, records = {}, [], []
    for event in request['events']:
        op, name = event['op'], event['id']
        if op not in ('submit', 'finish', 'cancel') or not isinstance(name, str) or not name:
            raise ValueError('event')
        queued = {item[0] for item in waiting}
        if op == 'submit':
            size = event['tokens']
            if type(size) is not int or not 0 < size <= cap:
                raise ValueError('tokens')
            if name in running or name in queued:
                result = {'error': 'duplicate'}
            else:
                waiting.append((name, size)); result = {'status': 'submitted'}
        elif op == 'finish':
            if name not in running:
                result = {'error': 'not_running'}
            else:
                del running[name]; result = {'status': 'finished'}
        elif name in running or name in queued:
            running.pop(name, None)
            waiting = [item for item in waiting if item[0] != name]
            result = {'status': 'cancelled'}
        else:
            result = {'error': 'unknown'}
        admitted = []
        while waiting and len(running) < slots and sum(running.values()) + waiting[0][1] <= cap:
            key, size = waiting.pop(0)
            running[key] = size; admitted.append(key)
        records.append(dict(result, admitted=admitted))
    return dict(events=records, running=list(running), waiting=[x[0] for x in waiting], used=sum(running.values()))
