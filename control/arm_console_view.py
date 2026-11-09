"""Local display-only Viser playback for console plans; never imports robot SDKs."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import viser
from viser.extras import ViserUrdf

from arm_console_trajectory import sample_trajectory
from arm_model import load_model, floor_height, DEFAULT_URDF, DEFAULT_POSES, PROFILES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--port', type=int, default=8611)
    parser.add_argument('--host', default='127.0.0.1')
    args = parser.parse_args()
    model, lying, standing = load_model(DEFAULT_URDF, DEFAULT_POSES)
    model.update_cfg(lying)
    model.update_cfg(dict(zip(PROFILES['joint_names'], [0.] * 6)))
    server = viser.ViserServer(host=args.host, port=args.port, label='PiPER 规划回放')
    if server.get_port() != args.port:
        server.stop()
        raise RuntimeError(f'三维预览端口 {args.port} 已被占用，拒绝切换到其他端口')
    server.gui.configure_theme(control_width='small', control_layout='collapsible',
        dark_mode=False, show_logo=False, show_share_button=False, brand_color=(36,95,218))
    server.gui.main_panel.dock_right()
    server.gui.main_panel.set_width(230)
    server.gui.main_panel.minimize()
    server.scene.set_up_direction('+z')
    root = server.scene.add_frame('/robot', show_axes=False)
    robot = ViserUrdf(server, model, root_node_name='/robot')
    server.scene.add_grid('/ground', width=2.5, height=2.5, plane='xy', cell_size=.1, section_size=.5)
    server.scene.add_frame('/robot/arm_base', axes_length=.09, axes_radius=.003,
        position=model.get_transform('piper_base_link')[:3,3],
        wxyz=np.roll(Rotation.from_matrix(model.get_transform('piper_base_link')[:3,:3]).as_quat(),1))
    heading = server.gui.add_markdown('正在等待控制台规划数据。')
    playing = server.gui.add_checkbox('播放规划', initial_value=False)
    replay = server.gui.add_button('从头播放')
    seek = server.gui.add_slider('回放时间 / 秒', min=0, max=12., step=.05, initial_value=0.)
    speed = server.gui.add_dropdown('回放速度', options=('0.5×','1×','2×'), initial_value='1×')
    jump = server.gui.add_dropdown('跳转阶段', options=('等待规划',), initial_value='等待规划')
    phase_text = server.gui.add_markdown('')
    server.gui.add_markdown('蓝线：流程参考段；橙线：目标规划段。\n\n回放控制只改变画面，不下发机械臂命令。')
    data = None
    handles = []
    object_handle = binding = initial_object = None

    def tcp(q):
        model.update_cfg(dict(zip(PROFILES['joint_names'], q)))
        matrix = model.get_transform('piper_flange_link', 'piper_base_link').copy()
        tip = data['geometry']['settings']['tool_tip_flange_m'] if data and data['action'] == 'switch' and data['geometry'] else [0,0,.1358]
        matrix[:3,3] += matrix[:3,:3] @ tip
        return matrix

    @server.on_client_connect
    def connect(client):
        client.camera.fov = .8
        client.camera.position = (1.35, 1.5, 1.2)
        client.camera.look_at = (0, 0, .42)
        client.camera.up_direction = (0,0,1)

    @replay.on_click
    def restart(_):
        seek.value = 0.
        playing.value = True

    @jump.on_update
    def jump_to(_):
        if data is None or _.client is None:
            return
        playing.value = False
        elapsed = 0.
        for frame in data['keyframes']:
            elapsed += frame['duration_s']
            if frame['label'] == jump.value:
                seek.value = min(seek.max, elapsed)
                break

    last = time.monotonic()
    checked_at, revision, previous_time = 0., None, -1.
    while True:
        now = time.monotonic()
        dt, last = min(now - last, .1), now
        if now - checked_at > .3:
            checked_at = now
            try:
                incoming = json.loads(args.snapshot.read_text())
            except (OSError, ValueError):
                incoming = None
            if incoming and incoming['revision'] != revision:
                data, revision = incoming, incoming['revision']
                playing.value = False
                seek.max = data['duration_s']
                jump.options = tuple(dict.fromkeys(f['label'] for f in data['keyframes']))
                jump.value = jump.options[0]
                seek.value = min(4., seek.max)
                heading.content = f'### {data["title"]}\n{data["notice"]}'
                with server.atomic():
                    for handle in handles:
                        handle.remove()
                    handles.clear()
                    model.update_cfg(lying if data['action'] == 'grab' else standing)
                    tcp([0.] * 6)
                    model.update_cfg({'piper_gripper':.04})
                    root.position = (0,0,floor_height(model))
                    previous_frame = data['keyframes'][0]
                    for index, frame in enumerate(data['keyframes'][1:]):
                        points = np.array([tcp((1-u)*np.array(previous_frame['joints_rad']) + u*np.array(frame['joints_rad']))[:3,3]
                                           for u in np.linspace(0,1,18)])
                        handles.append(server.scene.add_line_segments(f'/robot/arm_base/path_{index}_'+frame['phase'],
                            points=np.stack([points[:-1],points[1:]],axis=1),
                            colors=(230,145,39) if frame['kind']=='planned' else (65,121,213),
                            thickness=2., thickness_units='screen'))
                        previous_frame = frame
                    geometry = data['geometry']
                    object_handle = binding = initial_object = None
                    if geometry and data['action'] == 'switch':
                        normal, up = np.asarray(geometry['normal_base']), np.asarray(geometry['up_base'])
                        orientation = np.column_stack([np.cross(up, normal), up, normal])
                        position = geometry['press_point_base_m']
                        radius = geometry['safe_radius_m']
                        handles.append(server.scene.add_box('/robot/arm_base/switch_contact',
                            dimensions=(2*radius, 2*radius, .002), position=position,
                            wxyz=np.roll(Rotation.from_matrix(orientation).as_quat(), 1), color=(230,145,39)))
                        handles.append(server.scene.add_frame('/robot/arm_base/switch_normal',
                            position=position, wxyz=np.roll(Rotation.from_matrix(orientation).as_quat(), 1),
                            axes_length=.04, axes_radius=.001))
                        handles.append(server.scene.add_label('/robot/arm_base/switch_label',
                            '按上半部' if geometry['part'] == 'upper' else '按下半部', position=position))
                    elif geometry:
                        extent = np.array(geometry['object_extent_base_m'])
                        initial_object = np.eye(4)
                        if data['action'] == 'grab':
                            initial_object[:3,3] = (geometry['object_center_base_m'] if 'object_center_base_m' in geometry
                                else np.array(geometry['object_top_base_m']) - [0,0,extent[2]/2])
                            initial_object[:3,:3] = geometry.get('object_rotation_base', np.eye(3))
                            anchor = next(f for f in data['keyframes'] if f['phase']=='grasp')
                        else:
                            initial_object[:3,3] = geometry['release_object_center_base_m']
                            initial_object[:3,:3] = geometry['release_object_rotation']
                            anchor = next(f for f in data['keyframes'] if f['phase']=='release')
                        binding = np.linalg.inv(tcp(anchor['joints_rad'])) @ initial_object
                        center = initial_object[:3,3]
                        object_handle = server.scene.add_box('/robot/arm_base/object', dimensions=tuple(extent), color=(226,111,49))
                        handles.append(object_handle)
                        handles.append(server.scene.add_box('/robot/arm_base/support', dimensions=(.5,.36,.015),
                            position=(center[0],center[1],geometry['table_top_base_z_m']-.0075), color=(175,192,206)))
                        handles.append(server.scene.add_label('/robot/arm_base/support_label','支撑面示意 / 物体包络',
                            position=(center[0],center[1],geometry['table_top_base_z_m']-.04)))
                        if 'place_point_base_m' in geometry:
                            handles.append(server.scene.add_frame('/robot/arm_base/release_tcp', axes_length=.06,
                                axes_radius=.002, position=geometry['place_point_base_m']))
                previous_time = -1.
        if data is not None:
            if playing.value:
                seek.value = min(seek.max, seek.value + dt * float(speed.value[:-1]))
                if seek.value >= seek.max:
                    playing.value = False
            if seek.value != previous_time:
                sample = sample_trajectory(data, seek.value)
                with server.atomic():
                    robot.update_cfg(dict(zip(PROFILES['joint_names'], sample['joints_rad'])) | {'piper_gripper':sample['gripper_m']})
                    if object_handle is not None:
                        pose = tcp(sample['joints_rad']) @ binding if sample['carrying'] else initial_object
                        object_handle.position = pose[:3,3]
                        object_handle.wxyz = np.roll(Rotation.from_matrix(pose[:3,:3]).as_quat(),1)
                    phase_text.content = f'**{sample["label"]}** · {seek.value:.1f} / {seek.max:.1f} s\n\n示意时长；不表示实机执行进度。'
                previous_time = seek.value
        time.sleep(1/30)


if __name__ == '__main__':
    main()
