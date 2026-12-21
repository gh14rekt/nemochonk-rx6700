def solve(request):
    elapsed, attempts, delays = 0, 0, []
    for response in request['responses']:
        attempts += 1
        elapsed += response['latency_ms']
        if response['ok']:
            return dict(status='success', attempts=attempts, elapsed_ms=elapsed, delays_ms=delays)
        if not response['retryable'] or attempts > request['max_attempts']:
            return dict(status='failed', attempts=attempts, elapsed_ms=elapsed, delays_ms=delays)
        delay = min(request['base_delay_ms'] * attempts, request['max_delay_ms'])
        delays.append(delay); elapsed += delay
        if elapsed > request['timeout_ms']:
            return dict(status='timeout', attempts=attempts, elapsed_ms=elapsed, delays_ms=delays)
    return dict(status='failed', attempts=attempts, elapsed_ms=elapsed, delays_ms=delays)
