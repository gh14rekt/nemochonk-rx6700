def solve(request):
    for key in ('max_attempts', 'timeout_ms', 'base_delay_ms', 'max_delay_ms'):
        floor = 1 if key in ('max_attempts', 'timeout_ms') else 0
        if type(request[key]) is not int or request[key] < floor:
            raise ValueError(key)
    if len(request['responses']) < request['max_attempts']:
        raise ValueError('responses')
    for row in request['responses']:
        if type(row['ok']) is not bool or type(row['retryable']) is not bool:
            raise ValueError('boolean response fields')
        for key in ('latency_ms', 'retry_after_ms'):
            if type(row[key]) is not int or row[key] < 0:
                raise ValueError(key)
    elapsed, attempts, delays = 0, 0, []
    status = 'failed'
    for response in request['responses'][:request['max_attempts']]:
        attempts += 1
        if elapsed + response['latency_ms'] >= request['timeout_ms']:
            status, elapsed = 'timeout', request['timeout_ms']; break
        elapsed += response['latency_ms']
        if response['ok']:
            status = 'success'; break
        if not response['retryable'] or attempts == request['max_attempts']:
            break
        delay = max(min(request['base_delay_ms'] * 2 ** (attempts - 1), request['max_delay_ms']), response['retry_after_ms'])
        actual = min(delay, request['timeout_ms'] - elapsed)
        delays.append(actual); elapsed += actual
        if elapsed == request['timeout_ms']:
            status = 'timeout'; break
    return dict(status=status, attempts=attempts, elapsed_ms=elapsed, delays_ms=delays)
