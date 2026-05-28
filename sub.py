import roslibpy
import time

client = roslibpy.Ros(host='localhost', port=9090)
client.run()

def callback(message):
    # WrenchStamped has: header, wrench (force, torque)
    force = message['wrench']['force']
    torque = message['wrench']['torque']
    
    print("-" * 30)
    print(f"Force  -> x: {force['x']:.2f}, y: {force['y']:.2f}, z: {force['z']:.2f}")
    print(f"Torque -> x: {torque['x']:.2f}, y: {torque['y']:.2f}, z: {torque['z']:.2f}")

# Note: In roslibpy, you usually omit the '/msg/' part of the type string
listener = roslibpy.Topic(client, '/ft_data', 'geometry_msgs/WrenchStamped')
listener.subscribe(callback)

print("Connected! Listening for WrenchStamped data...")

try:
    while client.is_connected:
        time.sleep(0.1)
except KeyboardInterrupt:
    client.terminate()
