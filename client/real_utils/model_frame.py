"""Physical/model frame conversion owned by the workstation."""
import numpy as np

from expo_ft.env.contract import IMAGE_KEYS, mirror_image, model_inputs, reflect_cartesian_inplace


class ModelFrame:
    def __init__(self, config):
        config = config or {}
        if set(config) - {'mirror_images', 'mirror_robot_coordinates'}:
            raise ValueError('Unknown model_frame setting')
        images = config.get('mirror_images', {})
        if set(images) - {'side', 'wrist'}:
            raise ValueError('mirror_images accepts side and wrist')
        if 'mirror_robot_coordinates' not in config or set(images) != {'side', 'wrist'}:
            raise ValueError(
                'Set model_frame.mirror_images.side, model_frame.mirror_images.wrist, '
                'and model_frame.mirror_robot_coordinates explicitly in the robot config '
                '(use false when no reflection is needed)'
            )
        self.mirror_side_image = images['side']
        self.mirror_wrist_image = images['wrist']
        self.mirror_robot_coordinates = config['mirror_robot_coordinates']
        if any(type(x) is not bool for x in (
            self.mirror_side_image, self.mirror_wrist_image, self.mirror_robot_coordinates
        )):
            raise ValueError('Mirror settings must be booleans')

    def observation(self, observation):
        result = model_inputs(observation)
        for key, flip in zip(IMAGE_KEYS, (
            self.mirror_side_image, self.mirror_side_image, self.mirror_wrist_image
        )):
            if flip and key in result:
                result[key] = mirror_image(result[key])
        if self.mirror_robot_coordinates:
            pose = np.array(result['cartesian_position'], copy=True)
            if pose.shape != (6,):
                raise ValueError('Model frame requires six-component Cartesian pose')
            reflect_cartesian_inplace(pose)
            result['cartesian_position'] = pose
        return result

    def action(self, action):
        """Reflection is its own inverse: model→physical or executed physical→model."""
        result = np.array(action, dtype=np.float64, copy=True)
        if self.mirror_robot_coordinates:
            if result.shape != (7,):
                raise ValueError('Model frame requires seven-component Cartesian action')
            reflect_cartesian_inplace(result)
        return result
