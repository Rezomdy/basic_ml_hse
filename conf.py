# @author: Hokyee Jau
# @date: 2025/11/16

import os.path as osp

UCR_UEA_MULTIVARIATE_DATA_ROOT = osp.join('data')


UCR_UEA_MULTIVARIATE_DATASETS = [
    'ArticularyWordRecognition', 'AtrialFibrillation', 'BasicMotions', 'CharacterTrajectories', 'Cricket',
    'DuckDuckGeese', 'ERing', 'Epilepsy', 'FingerMovements',
    'HandMovementDirection', 'Handwriting', 'Heartbeat', 'JapaneseVowels',
    'MotorImagery', 'NATOPS', 'RacketSports', 'SelfRegulationSCP1',
    'SelfRegulationSCP2', 'SpokenArabicDigits', 'StandWalkJump', 'UWaveGestureLibrary',
    'PhonemeSpectra',
    'EigenWorms', 'EthanolConcentration', 'FaceDetection', 'LSST', 'Libras', 'PEMS-SF', 'PenDigits', 'InsectWingbeat',
]

UCR_UEA_MULTIVARIATE_SEQ_LENGTH = {'ArticularyWordRecognition': 144, 'AtrialFibrillation': 640, 'BasicMotions': 100,
                                   'CharacterTrajectories': 182, 'Cricket': 1197, 'DuckDuckGeese': 270,
                                   'EigenWorms': 17984, 'Epilepsy': 206, 'ERing': 65, 'EthanolConcentration': 1751,
                                   'FaceDetection': 62, 'FingerMovements': 50, 'HandMovementDirection': 400,
                                   'Handwriting': 152, 'Heartbeat': 405, 'InsectWingbeat': 22, 'JapaneseVowels': 29,
                                   'Libras': 45, 'LSST': 36, 'MotorImagery': 3000, 'NATOPS': 51, 'PEMS-SF': 144,
                                   'PenDigits': 8, 'PhonemeSpectra': 217, 'RacketSports': 30, 'SelfRegulationSCP1': 896,
                                   'SelfRegulationSCP2': 1152, 'SpokenArabicDigits': 93, 'StandWalkJump': 2500,
                                   'UWaveGestureLibrary': 315}
UCR_UEA_MULTIVARIATE_NVARS = {'ArticularyWordRecognition': 9, 'AtrialFibrillation': 2, 'BasicMotions': 6,
                              'CharacterTrajectories': 3, 'Cricket': 6, 'DuckDuckGeese': 1345, 'EigenWorms': 6,
                              'Epilepsy': 3, 'ERing': 4, 'EthanolConcentration': 3, 'FaceDetection': 144,
                              'FingerMovements': 28, 'HandMovementDirection': 10, 'Handwriting': 3, 'Heartbeat': 61,
                              'InsectWingbeat': 200, 'JapaneseVowels': 12, 'Libras': 2, 'LSST': 6, 'MotorImagery': 64,
                              'NATOPS': 24, 'PEMS-SF': 963, 'PenDigits': 2, 'PhonemeSpectra': 11, 'RacketSports': 6,
                              'SelfRegulationSCP1': 6, 'SelfRegulationSCP2': 7, 'SpokenArabicDigits': 13,
                              'StandWalkJump': 4, 'UWaveGestureLibrary': 3}
UCR_UEA_MULTIVARIATE_SAMPLE_SIZE = {'ArticularyWordRecognition': {'train': 220, 'valid': 55, 'test': 300},
                                    'AtrialFibrillation': {'train': 12, 'valid': 3, 'test': 15},
                                    'BasicMotions': {'train': 32, 'valid': 8, 'test': 40},
                                    'CharacterTrajectories': {'train': 1137, 'valid': 285, 'test': 1436},
                                    'Cricket': {'train': 86, 'valid': 22, 'test': 72},
                                    'DuckDuckGeese': {'train': 40, 'valid': 10, 'test': 50},
                                    'EigenWorms': {'train': 102, 'valid': 26, 'test': 131},
                                    'Epilepsy': {'train': 109, 'valid': 28, 'test': 138},
                                    'ERing': {'train': 24, 'valid': 6, 'test': 270},
                                    'EthanolConcentration': {'train': 208, 'valid': 53, 'test': 263},
                                    'FaceDetection': {'train': 4712, 'valid': 1178, 'test': 3524},
                                    'FingerMovements': {'train': 252, 'valid': 64, 'test': 100},
                                    'HandMovementDirection': {'train': 128, 'valid': 32, 'test': 74},
                                    'Handwriting': {'train': 120, 'valid': 30, 'test': 850},
                                    'Heartbeat': {'train': 163, 'valid': 41, 'test': 205},
                                    'InsectWingbeat': {'train': 20000, 'valid': 5000, 'test': 25000},
                                    'JapaneseVowels': {'train': 216, 'valid': 54, 'test': 370},
                                    'Libras': {'train': 144, 'valid': 36, 'test': 180},
                                    'LSST': {'train': 1967, 'valid': 492, 'test': 2466},
                                    'MotorImagery': {'train': 222, 'valid': 56, 'test': 100},
                                    'NATOPS': {'train': 144, 'valid': 36, 'test': 180},
                                    'PEMS-SF': {'train': 213, 'valid': 54, 'test': 173},
                                    'PenDigits': {'train': 5995, 'valid': 1499, 'test': 3498},
                                    'PhonemeSpectra': {'train': 2652, 'valid': 663, 'test': 3353},
                                    'RacketSports': {'train': 120, 'valid': 31, 'test': 152},
                                    'SelfRegulationSCP1': {'train': 214, 'valid': 54, 'test': 293},
                                    'SelfRegulationSCP2': {'train': 160, 'valid': 40, 'test': 180},
                                    'SpokenArabicDigits': {'train': 5279, 'valid': 1320, 'test': 2199},
                                    'StandWalkJump': {'train': 9, 'valid': 3, 'test': 15},
                                    'UWaveGestureLibrary': {'train': 96, 'valid': 24, 'test': 320}}
UCR_UEA_MULTIVARIATE_LABELS = {'ArticularyWordRecognition': [25], 'AtrialFibrillation': [3], 'BasicMotions': [4],
                               'CharacterTrajectories': [20], 'Cricket': [12], 'DuckDuckGeese': [5], 'EigenWorms': [5],
                               'Epilepsy': [4], 'ERing': [6], 'EthanolConcentration': [4], 'FaceDetection': [2],
                               'FingerMovements': [2], 'HandMovementDirection': [4], 'Handwriting': [26],
                               'Heartbeat': [2], 'InsectWingbeat': [10], 'JapaneseVowels': [9], 'Libras': [15],
                               'LSST': [14], 'MotorImagery': [2], 'NATOPS': [6], 'PEMS-SF': [7], 'PenDigits': [10],
                               'PhonemeSpectra': [39], 'RacketSports': [4], 'SelfRegulationSCP1': [2],
                               'SelfRegulationSCP2': [2], 'SpokenArabicDigits': [10], 'StandWalkJump': [3],
                               'UWaveGestureLibrary': [8]}
