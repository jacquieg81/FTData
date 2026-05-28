import xml.etree.ElementTree as ET
import numpy as np
import sys

urdf = 'delto_gripper_3f.urdf'
if len(sys.argv) > 1:
    urdf = sys.argv[1]

def compute_theta_from_urdf(urdf_path, link_name='delto_base_link'):
    tree = ET.parse(urdf_path)
    root = tree.getroot()

    # find link by name, try default and namespaced variants
    link = None
    for l in root.findall('link'):
        if l.get('name') == link_name:
            link = l
            break
    if link is None:
        for l in root.findall('.//{http://www.ros.org}link'):
            if l.get('name') == link_name:
                link = l
                break
    if link is None:
        raise ValueError(f"Link '{link_name}' not found in URDF")

    inertial = link.find('inertial')
    if inertial is None:
        inertial = link.find('{http://www.ros.org}inertial')
    if inertial is None:
        raise ValueError(f"No inertial tag for link '{link_name}' in URDF")

    # robustly find child tags (handle optional namespace)
    def find_child(elem, tag):
        c = elem.find(tag)
        if c is not None:
            return c
        # try common ROS namespace
        return elem.find(f'{{http://www.ros.org}}{tag}')

    mass_tag = find_child(inertial, 'mass')
    inertia_tag = find_child(inertial, 'inertia')
    origin_tag = find_child(inertial, 'origin')

    m = 0.0
    if mass_tag is not None and mass_tag.get('value') is not None:
        m = float(mass_tag.get('value'))

    cx = cy = cz = 0.0
    if origin_tag is not None and origin_tag.get('xyz'):
        try:
            xyz = [float(x) for x in origin_tag.get('xyz').split()]
            if len(xyz) >= 3:
                cx, cy, cz = xyz[0], xyz[1], xyz[2]
        except Exception:
            cx = cy = cz = 0.0

    if inertia_tag is not None:
        ixx = float(inertia_tag.get('ixx', '0'))
        iyy = float(inertia_tag.get('iyy', '0'))
        izz = float(inertia_tag.get('izz', '0'))
        ixy = float(inertia_tag.get('ixy', '0'))
        ixz = float(inertia_tag.get('ixz', '0'))
        iyz = float(inertia_tag.get('iyz', '0'))
    else:
        ixx = iyy = izz = ixy = ixz = iyz = 0.0

    theta = np.array([m, m * cx, m * cy, m * cz, ixx, iyy, izz, ixy, ixz, iyz], dtype=float)
    # debug prints
    print('mass=', m)
    print('com=', (cx, cy, cz))
    print('inertia=', (ixx, iyy, izz, ixy, ixz, iyz))
    return theta

if __name__ == '__main__':
    try:
        theta = compute_theta_from_urdf(urdf, link_name='delto_base_link')
        print('Theta:', theta)
    except Exception as e:
        print('Error:', e)
        sys.exit(1)
