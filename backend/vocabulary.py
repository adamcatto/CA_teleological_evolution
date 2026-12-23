from enum import IntEnum
from typing import List


class Vocabulary(IntEnum):
    """
    Marker base for CA vocabularies. Empty so concrete vocabularies can subclass and
    declare their own members (Python forbids extending an Enum once members exist).
    """
    pass


class NeuralCellularAutomatonVocabulary(Vocabulary):
    IGNORE = 0
    EMPTY = 1

    TRUE = 2
    FALSE = 3

    INTERMEDIATE_TRUTH_VALUE = 4

    INPUT_NEURON = 5

    HIDDEN_NEURON_1 = 6
    HIDDEN_NEURON_2 = 7
    HIDDEN_NEURON_3 = 8
    HIDDEN_NEURON_4 = 9

    SYNAPSE = 10

    OUTPUT_NEURON = 11

    VERTICAL_BOUNDARY = 12


class ParticleVocabulary(Vocabulary):
    """
    ``NeuralCellularAutomatonVocabulary`` plus the particles that carry a value along the axons. Kept apart
    because the networks of the REINFORCE trainer are sized by their vocabulary.
    """
    IGNORE = 0
    EMPTY = 1
    TRUE = 2
    FALSE = 3
    PARTICLE_1 = 13
    PARTICLE_2 = 14
    PARTICLE_3 = 15
    PARTICLE_4 = 16
    INPUT_NEURON = 5            # an input pixel whose value has left as a particle
    HIDDEN_NEURON_1 = 6
    HIDDEN_NEURON_2 = 7
    HIDDEN_NEURON_3 = 8
    HIDDEN_NEURON_4 = 9
    SYNAPSE = 10                # axon
    SYNAPSE_RECOVERING = 17     # axon pixel that a particle has just left, SYNAPSE again one step later
    OUTPUT_NEURON = 11
    VERTICAL_BOUNDARY = 12


def hidden_neuron_token_values(vocabulary_cls, num_types: int) -> List[int]:
    """
    Int token values for the first ``num_types`` hidden-neuron classes (1 → only
    `HIDDEN_NEURON_1`, 4 → `HIDDEN_NEURON_1`..`4`). Use for rewards, logit priors, and
    layout masking.
    """
    if num_types not in (1, 4):
        raise ValueError(f"num_hidden_neuron_types must be 1 or 4, got {num_types}")
    hs = (
        vocabulary_cls.HIDDEN_NEURON_1,
        vocabulary_cls.HIDDEN_NEURON_2,
        vocabulary_cls.HIDDEN_NEURON_3,
        vocabulary_cls.HIDDEN_NEURON_4,
    )
    return [int(t.value) for t in hs[:num_types]]


# Colors for visualization (not used in the automaton logic)
VOCABULARY_COLORS = {
    NeuralCellularAutomatonVocabulary.EMPTY.value: (0, 0, 0),
    NeuralCellularAutomatonVocabulary.TRUE.value: (0, 0, 255),
    NeuralCellularAutomatonVocabulary.FALSE.value: (255, 0, 0),
    NeuralCellularAutomatonVocabulary.INTERMEDIATE_TRUTH_VALUE.value: (255, 255, 0),
    NeuralCellularAutomatonVocabulary.INPUT_NEURON.value: (0, 255, 0),
    NeuralCellularAutomatonVocabulary.HIDDEN_NEURON_1.value: (255, 0, 255),
    NeuralCellularAutomatonVocabulary.HIDDEN_NEURON_2.value: (128, 128, 255),
    NeuralCellularAutomatonVocabulary.HIDDEN_NEURON_3.value: (255, 128, 128),
    NeuralCellularAutomatonVocabulary.HIDDEN_NEURON_4.value: (255, 255, 128),
    NeuralCellularAutomatonVocabulary.SYNAPSE.value: (255, 255, 255),
    NeuralCellularAutomatonVocabulary.OUTPUT_NEURON.value: (0, 255, 255),
    NeuralCellularAutomatonVocabulary.VERTICAL_BOUNDARY.value: (128, 128, 128),
}

PARTICLE_COLORS = {
    ParticleVocabulary.EMPTY.value: (17, 17, 17),
    ParticleVocabulary.TRUE.value: (64, 96, 255),
    ParticleVocabulary.FALSE.value: (255, 60, 60),
    ParticleVocabulary.PARTICLE_1.value: (255, 255, 255),
    ParticleVocabulary.PARTICLE_2.value: (0, 225, 255),
    ParticleVocabulary.PARTICLE_3.value: (255, 165, 0),
    ParticleVocabulary.PARTICLE_4.value: (255, 130, 225),
    ParticleVocabulary.INPUT_NEURON.value: (70, 84, 130),
    ParticleVocabulary.HIDDEN_NEURON_1.value: (150, 36, 36),
    ParticleVocabulary.HIDDEN_NEURON_2.value: (128, 66, 24),
    ParticleVocabulary.HIDDEN_NEURON_3.value: (122, 38, 94),
    ParticleVocabulary.HIDDEN_NEURON_4.value: (88, 56, 140),
    ParticleVocabulary.SYNAPSE.value: (62, 125, 35),
    ParticleVocabulary.SYNAPSE_RECOVERING.value: (34, 68, 22),
    ParticleVocabulary.OUTPUT_NEURON.value: (255, 240, 40),
    ParticleVocabulary.VERTICAL_BOUNDARY.value: (128, 128, 128),
}
