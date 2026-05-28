import time
from collections import deque

import roslibpy


class FTReceiverMonitor:
    def __init__(self, host='localhost', port=9090, topic_name='/ft_data', window_seconds=1.0):
        self.client = roslibpy.Ros(host=host, port=port)
        self.topic = roslibpy.Topic(self.client, topic_name, 'geometry_msgs/WrenchStamped')

        self.window_seconds = float(window_seconds)
        self.message_times = deque()
        self.message_count = 0
        self.last_message_time = None
        self.first_message_time = None

    def start(self):
        print('Connecting to ROS Bridge...')
        self.client.run()
        if not self.client.is_connected:
            print('Failed to connect to rosbridge. Is it running?')
            return

        print('Connected successfully! Monitoring FT message arrival rate...')
        self.topic.subscribe(self._callback)

        try:
            while self.client.is_connected:
                self._prune_old_samples()
                self._print_status()
                time.sleep(0.5)
        except KeyboardInterrupt:
            print('\nDisconnecting...')
            self.client.terminate()

    def _callback(self, message):
        now = time.time()
        self.message_count += 1
        self.last_message_time = now
        if self.first_message_time is None:
            self.first_message_time = now
        self.message_times.append(now)
        self._prune_old_samples(now)

    def _prune_old_samples(self, now=None):
        if now is None:
            now = time.time()
        cutoff = now - self.window_seconds
        while self.message_times and self.message_times[0] < cutoff:
            self.message_times.popleft()

    def _print_status(self):
        now = time.time()
        recent_count = len(self.message_times)
        rate_hz = recent_count / self.window_seconds

        if self.last_message_time is None:
            age_text = 'waiting for first message'
        else:
            age = now - self.last_message_time
            age_text = f'last age={age:.3f}s'

        if self.first_message_time is None:
            uptime_text = 'uptime=0.0s'
        else:
            uptime_text = f'uptime={now - self.first_message_time:.1f}s'

        line = (
            f'FT RX: total={self.message_count} | '
            f'window={recent_count}/{self.window_seconds:.1f}s ({rate_hz:.2f} Hz) | '
            f'{age_text} | {uptime_text}'
        )
        print('\r' + line + ' ' * 20, end='', flush=True)


if __name__ == '__main__':
    monitor = FTReceiverMonitor()
    monitor.start()
