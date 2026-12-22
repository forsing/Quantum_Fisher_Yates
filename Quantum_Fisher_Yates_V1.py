# Quantum_Fisher_Yates 



# =====================================================================
# Quantum_Fisher_Yates_V1.py
# =====================================================================
#
# QUANTUM FISHER-YATES
#
# Quantum Historical Memory
# Dual Coherent Selection Channels
# Quantum Weighted Fisher-Yates
# Selection Without Replacement
# Exact Unordered Probability
# Exact Branch and Bound MAP
#
# NO CLASSICAL ML
# NO REGRESSION
# NO ADAM
# NO RANDOM SAMPLING
# NO HISTORY SHUFFLING
#
# LOTO 7/39
# Python 3.11.13
# Qiskit 1.4.4
# Apple M1 Pro 16 GB RAM
#
# =====================================================================


import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import math
import random
import hashlib
import itertools
import heapq
import re

from pathlib import Path
from dataclasses import dataclass

import numpy as np

from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from qiskit.quantum_info import Operator
from qiskit.circuit.library import DiagonalGate


# =====================================================================
# REPRODUKTIVNOST
# =====================================================================

random.seed(39)
np.random.seed(39)


# =====================================================================
# CSV FAJLOVI
# =====================================================================



FILES = (
    Path("/Users/4c/Desktop/GHQ/data/loto7_4740_k101.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4740_k101_loto_2992.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4740_k101_loto_plus_1748.csv"),
)



# =====================================================================
# KONFIGURACIJA
# =====================================================================

N = 39
K = 7

ADDRESS_QUBITS = 6
CHANNEL_QUBITS = 1
TOTAL_QUBITS = 7

ADDRESS_DIMENSION = 64
TOTAL_DIMENSION = 128

ACTIVE_DIMENSION = 78

MAX_RUN = 4

TRAIN_FRACTION = 0.70
VALIDATION_FRACTION = 0.15

MIN_ROWS = 150

EPS = 1.0e-14

DETAILS = False
RUN_INTERNAL_CHECKS = True

LINE = "=" * 66

ACTIVE_INDICES = np.concatenate((
    np.arange(N),
    ADDRESS_DIMENSION + np.arange(N)
)).astype(np.int64)


# =====================================================================
# PARAMETRI KVANTNE EVOLUCIJE
# =====================================================================

@dataclass(frozen=True)
class QuantumConfiguration:

    history_phase: float

    transition_phase: float

    mixing_phase: float

    channel_angle: float


CONFIGURATIONS = (

    QuantumConfiguration(
        0.0008,
        0.0011,
        0.071,
        0.031
    ),

    QuantumConfiguration(
        0.0015,
        0.0021,
        0.113,
        0.047
    ),

    QuantumConfiguration(
        0.0027,
        0.0038,
        0.173,
        0.067
    ),

    QuantumConfiguration(
        0.0045,
        0.0063,
        0.239,
        0.089
    ),

    QuantumConfiguration(
        0.0070,
        0.0098,
        0.311,
        0.117
    ),

)


# =====================================================================
# POMOCNE FUNKCIJE
# =====================================================================

def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def format_combination(combination):

    return " ".join(
        f"{int(number):02d}"
        for number in combination
    )


def maximum_run(combination):

    longest = 0
    current = 0
    previous = -2

    for value in sorted(combination):

        if value == previous + 1:

            current += 1

        else:

            current = 1

        longest = max(
            longest,
            current
        )

        previous = value

    return longest


def validate_combination(combination):

    require(
        len(combination) == K,
        "NEXT nema sedam brojeva."
    )

    require(
        len(set(combination)) == K,
        "NEXT sadrzi duplikate."
    )

    require(
        min(combination) >= 1
        and max(combination) <= N,
        "NEXT ima broj izvan intervala 1-39."
    )

    require(
        maximum_run(combination) <= MAX_RUN,
        "NEXT ima vise od cetiri uzastopna broja."
    )


def make_signature(*arrays):

    digest = hashlib.sha256()

    for array in arrays:

        value = np.ascontiguousarray(array)

        digest.update(
            str(value.shape).encode("ascii")
        )

        digest.update(
            value.tobytes()
        )

    return digest.hexdigest()


# =====================================================================
# UCITAVANJE CSV FAJLOVA
# =====================================================================

def load_csv(path):

    if not path.is_file():

        raise FileNotFoundError(
            f"CSV fajl nije pronadjen: {path}"
        )

    rows = []

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as handle:

        for line_number, raw in enumerate(handle, 1):

            line = raw.strip().replace('"', "")

            if not line:
                continue

            parts = [
                item
                for item in re.split(r"[,;\s|]+", line)
                if item
            ]

            if len(parts) != K:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    f"ocekujem 7 brojeva, dobijeno {len(parts)}."
                )

            try:

                values = tuple(
                    sorted(int(item) for item in parts)
                )

            except ValueError as error:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "neispravan ceo broj."
                ) from error

            if (
                len(set(values)) != K
                or min(values) < 1
                or max(values) > N
            ):

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "neispravna kombinacija."
                )

            rows.append(values)

    require(
        len(rows) >= MIN_ROWS,
        "Nedovoljno istorijskih kola."
    )

    draws = np.asarray(
        rows,
        dtype=np.int64
    )

    encoded = np.zeros(
        (len(draws), N),
        dtype=np.uint8
    )

    encoded[
        np.arange(len(draws))[:, None],
        draws - 1
    ] = 1

    require(
        np.all(encoded.sum(axis=1) == K),
        "Neispravno kodiranje istorijskih kola."
    )

    return draws, encoded


# =====================================================================
# KVANTNA SUPERPOZICIJA ADRESA
# =====================================================================
#
# q0 ... q5:
#     adresa broja
#
# q6:
#     kvantni kanal izbora
#
# Aktivna stanja:
#
#     |0>|0 ... 38>
#     |1>|0 ... 38>
#
# Preostalih 50 baznih stanja ostaju izolovana.
#
# =====================================================================

def initial_quantum_state():

    amplitudes = np.zeros(
        TOTAL_DIMENSION,
        dtype=np.complex128
    )

    amplitudes[:N] = (
        1.0 / math.sqrt(N)
    )

    circuit = QuantumCircuit(
        TOTAL_QUBITS
    )

    circuit.initialize(
        amplitudes,
        list(range(TOTAL_QUBITS))
    )

    circuit.h(6)

    circuit.s(6)

    state = Statevector.from_instruction(
        circuit
    )

    result = np.asarray(
        state.data[ACTIVE_INDICES],
        dtype=np.complex128
    ).copy()

    require(
        abs(
            np.vdot(result, result).real - 1.0
        ) < 1.0e-10,
        "Pocetno stanje nije normalizovano."
    )

    return result


# =====================================================================
# GENERALIZOVANA GROVEROVA INTERFERENCIJA
# =====================================================================
#
# Aktivna uniformna superpozicija:
#
#     |s> = suma_i |i> / sqrt(39)
#
# Operator:
#
#     D(phi) = I + (exp(i phi)-1) |s><s|
#
# D(phi) je unitarna rotacija oko aktivne superpozicije.
#
# Uniformno stanje sluzi samo za pripremu kvantne memorije.
#
# Prediktivne amplitude nastaju istorijskom evolucijom.
#
# =====================================================================

def address_diffusion(phase):

    vector = np.zeros(
        ADDRESS_DIMENSION,
        dtype=np.complex128
    )

    vector[:N] = (
        1.0 / math.sqrt(N)
    )

    projector = np.outer(
        vector,
        vector.conj()
    )

    operator = (
        np.eye(
            ADDRESS_DIMENSION,
            dtype=np.complex128
        )
        + (np.exp(1j * phase) - 1.0)
        * projector
    )

    require(
        np.allclose(
            operator.conj().T @ operator,
            np.eye(ADDRESS_DIMENSION),
            atol=1.0e-10,
            rtol=0.0
        ),
        "Adresna difuzija nije unitarna."
    )

    return operator


# =====================================================================
# KVANTNI OPERATOR DVA KANALA
# =====================================================================

class QuantumFisherYatesMemory:

    def __init__(self, configuration):

        self.configuration = configuration

        self.state = initial_quantum_state()

        self.transitions = 0

        self.mixer_circuit = (
            self.build_mixer_circuit()
        )

        full_operator = np.asarray(
            Operator(
                self.mixer_circuit
            ).data,
            dtype=np.complex128
        )

        self.operator = full_operator[
            np.ix_(
                ACTIVE_INDICES,
                ACTIVE_INDICES
            )
        ].copy()

        require(
            np.allclose(
                self.operator.conj().T @ self.operator,
                np.eye(ACTIVE_DIMENSION),
                atol=1.0e-9,
                rtol=0.0
            ),
            "Aktivni kvantni prostor nije zatvoren."
        )

    def build_mixer_circuit(self):

        config = self.configuration

        first = address_diffusion(
            config.mixing_phase
        )

        second = address_diffusion(
            -0.73 * config.mixing_phase
        )

        joint = np.zeros(
            (TOTAL_DIMENSION, TOTAL_DIMENSION),
            dtype=np.complex128
        )

        joint[
            :ADDRESS_DIMENSION,
            :ADDRESS_DIMENSION
        ] = first

        joint[
            ADDRESS_DIMENSION:,
            ADDRESS_DIMENSION:
        ] = second

        circuit = QuantumCircuit(
            TOTAL_QUBITS
        )

        circuit.unitary(
            joint,
            list(range(TOTAL_QUBITS))
        )

        circuit.ry(
            config.channel_angle,
            6
        )

        circuit.rz(
            0.61 * config.channel_angle,
            6
        )

        return circuit

    def historical_phases(
        self,
        previous,
        observed
    ):

        previous = np.asarray(
            previous,
            dtype=np.float64
        )

        observed = np.asarray(
            observed,
            dtype=np.float64
        )

        config = self.configuration

        entered = (
            observed * (1.0 - previous)
        )

        retained = (
            observed * previous
        )

        departed = (
            previous * (1.0 - observed)
        )

        first_phase = (
            config.history_phase * observed
            + config.transition_phase * retained
            - 0.41 * config.transition_phase * departed
        )

        second_phase = (
            -config.history_phase * previous
            + config.transition_phase * entered
            - 0.37 * config.transition_phase * retained
        )

        return np.concatenate((
            first_phase,
            second_phase
        ))

    def normalize(self):

        norm = float(
            np.linalg.norm(self.state)
        )

        require(
            math.isfinite(norm)
            and abs(norm - 1.0) < 1.0e-8,
            "Kvantna memorija ne cuva normu."
        )

        self.state /= norm

    def update(
        self,
        previous,
        observed
    ):

        phases = self.historical_phases(
            previous,
            observed
        )

        # Egzaktna dijagonalna fazna operacija.

        encoded = (
            self.state
            * np.exp(1j * phases)
        )

        # Kompajlirani Qiskit propagator.

        self.state = np.einsum(
            "ij,j->i",
            self.operator,
            encoded
        )

        self.transitions += 1

        if self.transitions % 128 == 0:

            self.normalize()

    def predict(self):

        amplitudes = self.state.reshape(
            2,
            N
        )

        born = np.abs(
            amplitudes
        ) ** 2

        channel_mass = born.sum(
            axis=1
        )

        require(
            abs(
                float(channel_mass.sum()) - 1.0
            ) < 1.0e-8,
            "Kvantni kanali nisu normalizovani."
        )

        require(
            np.all(channel_mass > EPS),
            "Kvantni kanal ima nultu masu."
        )

        weights = (
            born / channel_mass[:, None]
        )

        weights = np.maximum(
            weights,
            EPS
        )

        weights /= weights.sum(
            axis=1,
            keepdims=True
        )

        channel_mass /= channel_mass.sum()

        return (
            weights,
            channel_mass
        )


# =====================================================================
# HRONOLOSKA KVANTNA EVOLUCIJA
# =====================================================================

@dataclass
class QuantumSequence:

    weights: np.ndarray

    channel_mass: np.ndarray

    model: QuantumFisherYatesMemory


def run_sequence(
    encoded,
    configuration,
    start_scoring,
    stop_transition
):

    require(
        0 <= start_scoring < stop_transition <= len(encoded) - 1,
        "Neispravan istorijski interval."
    )

    model = QuantumFisherYatesMemory(
        configuration
    )

    size = (
        stop_transition
        - start_scoring
    )

    weights = np.empty(
        (size, 2, N),
        dtype=np.float64
    )

    channel_mass = np.empty(
        (size, 2),
        dtype=np.float64
    )

    for position in range(stop_transition):

        # Predikcija se formira pre upisa stvarnog rezultata.

        if position >= start_scoring:

            destination = (
                position
                - start_scoring
            )

            (
                weights[destination],
                channel_mass[destination]
            ) = model.predict()

        # Tek sada koristimo naredno poznato kolo.

        model.update(
            encoded[position],
            encoded[position + 1]
        )

    model.normalize()

    require(
        model.transitions == stop_transition,
        "Nisu obradjeni svi istorijski prelazi."
    )

    return QuantumSequence(
        weights=weights,
        channel_mass=channel_mass,
        model=model
    )


# =====================================================================
# QUANTUM WEIGHTED FISHER-YATES
# =====================================================================
#
# Aktivni skup:
#
#     A = {1, 2, ..., 39}
#
# U svakom koraku:
#
#     P(i | A) = w_i / suma_(j u A) w_j
#
# Izabrani clan se zamenjuje poslednjim aktivnim clanom.
#
# Aktivni skup se smanjuje:
#
#     39 -> 38 -> 37 -> 36 -> 35 -> 34 -> 33
#
# Posle sedmog izbora ostaju 32 neizabrana broja.
#
# Nema slucajnog uzorkovanja.
#
# Racunamo sve redoslede koji dovode do iste sedmorke.
#
# =====================================================================


# =====================================================================
# PODSKUPOVI I PRELAZI
# =====================================================================
#
# Sedam brojeva ima:
#
#     2^7 = 128 podskupova.
#
# Dinamicko programiranje sabira svih 7! putanja
# bez pojedinacnog generisanja svake permutacije.
#
# =====================================================================

def build_subset_layers(cardinality):

    layers = []

    for size in range(1, cardinality + 1):

        masks = []

        parents = []

        selected = []

        for combination in itertools.combinations(
            range(cardinality),
            size
        ):

            mask = sum(
                1 << index
                for index in combination
            )

            masks.append(mask)

            parents.append([
                mask ^ (1 << index)
                for index in combination
            ])

            selected.append(
                list(combination)
            )

        layers.append((
            np.asarray(masks, dtype=np.int64),
            np.asarray(parents, dtype=np.int64),
            np.asarray(selected, dtype=np.int64)
        ))

    return tuple(layers)


SUBSET_LAYERS = build_subset_layers(K)


# =====================================================================
# EGZAKTNA VEROVATNOCA NEUREDJENE KOMBINACIJE
# =====================================================================
#
# F(prazan skup) = 1
#
# F(S) =
#
# suma_(i u S)
#
#     F(S bez i)
#
#     *
#
#     w_i / (1 - suma_(j u S bez i) w_j)
#
# Poslednji izabrani broj moze biti bilo koji clan S.
#
# Ovim sabiramo sve moguce redoslede.
#
# =====================================================================

def unordered_probability(
    selected_weights,
    cardinality=K
):

    selected_weights = np.asarray(
        selected_weights,
        dtype=np.float64
    )

    if selected_weights.ndim == 1:

        selected_weights = selected_weights[None, :]

    batch, width = selected_weights.shape

    require(
        width == cardinality,
        "Pogresan broj izabranih tezina."
    )

    require(
        np.all(selected_weights > 0.0),
        "Neispravna Bornova tezina."
    )

    if cardinality == K:

        layers = SUBSET_LAYERS

    else:

        layers = build_subset_layers(
            cardinality
        )

    subset_count = 1 << cardinality

    probabilities = np.zeros(
        (batch, subset_count),
        dtype=np.float64
    )

    subset_mass = np.zeros_like(
        probabilities
    )

    probabilities[:, 0] = 1.0

    for masks, parents, selected in layers:

        current_weights = selected_weights[
            :,
            selected
        ]

        parent_mass = subset_mass[
            :,
            parents
        ]

        denominator = (
            1.0 - parent_mass
        )

        require(
            np.all(denominator > 0.0),
            "Fisher-Yates ima nepozitivan imenilac."
        )

        contributions = (
            probabilities[:, parents]
            * current_weights
            / denominator
        )

        probabilities[:, masks] = (
            contributions.sum(axis=2)
        )

        subset_mass[:, masks] = (
            current_weights.sum(axis=2)
        )

    result = probabilities[:, -1]

    require(
        np.all(np.isfinite(result))
        and np.all(result > 0.0)
        and np.all(result <= 1.0 + 1.0e-8),
        "Neispravna verovatnoca neuredjene kombinacije."
    )

    return result


# =====================================================================
# ZAJEDNICKA RASPODELA DVA KVANTNA KANALA
# =====================================================================
#
# Kanal se bira jednom za celu sedmorku.
#
# P(S) =
#
#     p0 * F0(S)
#     +
#     p1 * F1(S)
#
# Obe raspodele su normalizovane po svim
# neuredjenim podskupovima velicine sedam.
#
# Zato je i njihova mesavina normalizovana.
#
# =====================================================================

def mixture_probability(
    weights,
    channel_mass,
    selected,
    cardinality=K
):

    weights = np.asarray(
        weights,
        dtype=np.float64
    )

    channel_mass = np.asarray(
        channel_mass,
        dtype=np.float64
    )

    selected = np.asarray(
        selected,
        dtype=np.int64
    )

    if weights.ndim == 2:

        weights = weights[None, :, :]

    if channel_mass.ndim == 1:

        channel_mass = channel_mass[None, :]

    if selected.ndim == 1:

        selected = selected[None, :]

    batch = len(selected)

    if len(weights) == 1 and batch > 1:

        weights = np.broadcast_to(
            weights,
            (batch, 2, weights.shape[2])
        )

    if len(channel_mass) == 1 and batch > 1:

        channel_mass = np.broadcast_to(
            channel_mass,
            (batch, 2)
        )

    rows = np.arange(batch)[:, None]

    result = np.zeros(
        batch,
        dtype=np.float64
    )

    for channel in range(2):

        local = weights[
            rows,
            channel,
            selected
        ]

        probabilities = unordered_probability(
            local,
            cardinality
        )

        result += (
            channel_mass[:, channel]
            * probabilities
        )

    require(
        np.all(result > 0.0)
        and np.all(result <= 1.0 + 1.0e-8),
        "Neispravna zajednicka Fisher-Yates raspodela."
    )

    return result


# =====================================================================
# NEGATIVE LOG LIKELIHOOD
# =====================================================================

def score_sequence(
    sequence,
    targets
):

    selected = np.asarray(
        targets,
        dtype=np.int64
    ) - 1

    require(
        len(sequence.weights) == len(selected),
        "Istorijske predikcije i ciljevi nisu poravnati."
    )

    probabilities = mixture_probability(
        sequence.weights,
        sequence.channel_mass,
        selected
    )

    nll = -float(
        np.mean(np.log(probabilities))
    )

    require(
        math.isfinite(nll),
        "NLL nije konacan."
    )

    return nll


# =====================================================================
# HRONOLOSKA VALIDACIJA
# =====================================================================

def select_configuration(
    encoded,
    draws,
    train_end,
    validation_end
):

    validation_targets = draws[
        train_end + 1:
        validation_end + 1
    ]

    best_configuration = None

    best_nll = math.inf

    scores = []

    for configuration in CONFIGURATIONS:

        sequence = run_sequence(
            encoded,
            configuration,
            train_end,
            validation_end
        )

        nll = score_sequence(
            sequence,
            validation_targets
        )

        scores.append((
            configuration,
            nll
        ))

        if nll < best_nll:

            best_nll = nll

            best_configuration = configuration

    require(
        best_configuration is not None,
        "Validacija nije izabrala konfiguraciju."
    )

    return (
        best_configuration,
        best_nll,
        scores
    )


# =====================================================================
# DIREKTNA FISHER-YATES ZAMENA
# =====================================================================
#
# Kontrolna implementacija redosleda.
#
# Svaki broj se bira iz trenutno aktivnog dela niza.
#
# Nakon izbora vrsi se zamena sa poslednjim
# aktivnim elementom i smanjenje duzine niza.
#
# =====================================================================

def direct_fisher_yates_probability(
    weights,
    ordered_selection
):

    weights = np.asarray(
        weights,
        dtype=np.float64
    )

    width = len(weights)

    active = list(range(width))

    positions = list(range(width))

    active_size = width

    remaining_mass = float(
        weights.sum()
    )

    probability = 1.0

    for selected in ordered_selection:

        selected = int(selected)

        position = positions[selected]

        require(
            position < active_size,
            "Ponovljen izbor Fisher-Yates elementa."
        )

        probability *= (
            float(weights[selected])
            / remaining_mass
        )

        last_position = active_size - 1

        last_element = active[last_position]

        active[position], active[last_position] = (
            active[last_position],
            active[position]
        )

        positions[selected] = last_position

        positions[last_element] = position

        remaining_mass -= float(
            weights[selected]
        )

        active_size -= 1

    return probability


def direct_unordered_probability(
    weights,
    selected
):

    return math.fsum(
        direct_fisher_yates_probability(
            weights,
            permutation
        )
        for permutation in itertools.permutations(
            selected
        )
    )


# =====================================================================
# GORNJA GRANICA ZA EGZAKTNI MAP
# =====================================================================
#
# Fisher-Yates raspodela sa izborom proporcionalnim
# aktivnim tezinama odgovara eksponencijalnoj trci.
#
# Zamena izabranog elementa jacim neizabranim
# elementom ne smanjuje verovatnocu podskupa.
#
# Zato se maksimum pojedinacnog kanala pod zadatim
# obaveznim i zabranjenim elementima dobija izborom
# najvecih preostalih tezina.
#
# Za mesavinu dva kanala:
#
# max(p0 F0 + p1 F1)
#
# <= p0 max(F0) + p1 max(F1)
#
# Ova granica koristi se za egzaktno odsecanje grana.
#
# =====================================================================

def build_priority_order(
    weights,
    channel_mass
):

    combined = (
        channel_mass[0] * weights[0]
        + channel_mass[1] * weights[1]
    )

    return np.argsort(
        -combined,
        kind="stable"
    )


def mask_to_indices(mask, width):

    return tuple(
        index
        for index in range(width)
        if mask & (1 << index)
    )


def illegal_run_mask(
    mask,
    width,
    maximum_allowed
):

    length = maximum_allowed + 1

    template = (
        1 << length
    ) - 1

    for start in range(
        width - length + 1
    ):

        current = template << start

        if mask & current == current:

            return current

    return 0


# =====================================================================
# EGZAKTNA VEKTORIZOVANA PRETRAGA
# =====================================================================
#
# Kandidati se predstavljaju kao sortirane sedmorke.
#
# Pre pune Fisher-Yates rekurzije primenjuje se
# stroga gornja granica verovatnoce.
#
# Za svaku putanju:
#
# P(path) = proizvod w_i / proizvod preostalih masa.
#
# Najmanji proizvod imenilaca dobija se kada
# najvece izabrane tezine prve napustaju aktivni skup.
#
# Svaka sedmorka ima K! putanja.
#
# =====================================================================

def probability_upper_bound(
    weights,
    candidates
):

    selected = weights[candidates]

    ordered = np.sort(
        selected,
        axis=1
    )[:, ::-1]

    cumulative = np.cumsum(
        ordered,
        axis=1
    )

    denominators = (
        1.0 - cumulative[:, :-1]
    )

    require(
        np.all(denominators > 0.0),
        "Neispravna granica Fisher-Yates imenilaca."
    )

    numerator = np.prod(
        selected,
        axis=1
    )

    denominator = np.prod(
        denominators,
        axis=1
    )

    return (
        math.factorial(candidates.shape[1])
        * numerator
        / denominator
    )


def allowed_rows(candidates):

    allowed = np.ones(
        len(candidates),
        dtype=bool
    )

    for start in range(
        candidates.shape[1] - MAX_RUN
    ):

        allowed &= (
            candidates[:, start + MAX_RUN]
            - candidates[:, start]
            != MAX_RUN
        )

    return allowed


def make_triples(start, stop):

    width = stop - start

    if width < 3:

        return np.empty(
            (0, 3),
            dtype=np.int16
        )

    iterator = itertools.combinations(
        range(start, stop),
        3
    )

    return np.fromiter(
        itertools.chain.from_iterable(iterator),
        dtype=np.int16,
        count=3 * math.comb(width, 3)
    ).reshape(-1, 3)


# =====================================================================
# POČETNA DONJA GRANICA
# =====================================================================

def initial_candidates(weights, channel_mass):

    priority = build_priority_order(
        weights,
        channel_mass
    )

    orders = (
        priority,
        np.argsort(-weights[0], kind="stable"),
        np.argsort(-weights[1], kind="stable")
    )

    result = set()

    for order in orders:

        chosen = []

        for index in order:

            trial = sorted(
                chosen + [int(index)]
            )

            if maximum_run(trial) <= MAX_RUN:

                chosen = trial

            if len(chosen) == K:

                result.add(tuple(chosen))

                break

    require(
        bool(result),
        "Nije pronadjen pocetni dozvoljeni kandidat."
    )

    return np.asarray(
        sorted(result),
        dtype=np.int64
    )


# =====================================================================
# EXACT GLOBAL MAP
# =====================================================================

@dataclass
class MAPResult:

    combination: tuple

    probability: float

    visited: int

    evaluated: int

    pruned: int


def exact_global_map(
    weights,
    channel_mass,
    batch_size=16384
):

    width = weights.shape[1]

    require(
        width >= K,
        "Nedovoljno brojeva za MAP."
    )

    seeds = initial_candidates(
        weights,
        channel_mass
    )

    seed_probabilities = mixture_probability(
        weights,
        channel_mass,
        seeds
    )

    best_index = int(
        np.argmax(seed_probabilities)
    )

    best_probability = float(
        seed_probabilities[best_index]
    )

    best_combination = tuple(
        int(x) + 1
        for x in seeds[best_index]
    )

    visited = 0
    evaluated = 0
    pruned = 0

    for pivot in range(3, width - 3):

        left = make_triples(
            0,
            pivot
        )

        right = make_triples(
            pivot + 1,
            width
        )

        total = len(left) * len(right)

        if total == 0:
            continue

        for start in range(
            0,
            total,
            batch_size
        ):

            stop = min(
                start + batch_size,
                total
            )

            indices = np.arange(
                start,
                stop,
                dtype=np.int64
            )

            candidates = np.empty(
                (len(indices), K),
                dtype=np.int16
            )

            candidates[:, :3] = left[
                indices // len(right)
            ]

            candidates[:, 3] = pivot

            candidates[:, 4:] = right[
                indices % len(right)
            ]

            visited += len(candidates)

            candidates = candidates[
                allowed_rows(candidates)
            ]

            if not len(candidates):
                continue

            upper = (
                channel_mass[0]
                * probability_upper_bound(
                    weights[0],
                    candidates
                )
                +
                channel_mass[1]
                * probability_upper_bound(
                    weights[1],
                    candidates
                )
            )

            keep = (
                upper
                >= best_probability * (1.0 - 1.0e-11)
            )

            pruned += int(
                np.count_nonzero(~keep)
            )

            candidates = candidates[keep]

            if not len(candidates):
                continue

            # Puna rekurzija samo za kandidate
            # koji mogu poboljsati postojeci maksimum.

            for offset in range(
                0,
                len(candidates),
                512
            ):

                subset = candidates[
                    offset:offset + 512
                ]

                probabilities = mixture_probability(
                    weights,
                    channel_mass,
                    subset
                )

                evaluated += len(subset)

                position = int(
                    np.argmax(probabilities)
                )

                value = float(
                    probabilities[position]
                )

                combination = tuple(
                    int(x) + 1
                    for x in subset[position]
                )

                if (
                    value > best_probability
                    or (
                        value == best_probability
                        and combination < best_combination
                    )
                ):

                    best_probability = value

                    best_combination = combination

    require(
        visited == math.comb(width, K),
        "MAP nije obuhvatio sve sedmorke."
    )

    return MAPResult(
        combination=best_combination,
        probability=best_probability,
        visited=visited,
        evaluated=evaluated,
        pruned=pruned
    )


# =====================================================================
# NEXT
# =====================================================================

def predict_next(model):

    model.normalize()

    weights, channel_mass = model.predict()

    result = exact_global_map(
        weights,
        channel_mass
    )

    validate_combination(
        result.combination
    )

    selected = tuple(
        number - 1
        for number in result.combination
    )

    # Nezavisna provera svih 5040 redosleda
    # za pobednicku kombinaciju.

    direct_first = direct_unordered_probability(
        weights[0],
        selected
    )

    direct_second = direct_unordered_probability(
        weights[1],
        selected
    )

    direct = (
        channel_mass[0] * direct_first
        + channel_mass[1] * direct_second
    )

    require(
        math.isclose(
            direct,
            result.probability,
            rel_tol=1.0e-9,
            abs_tol=1.0e-16
        ),
        "MAP se ne slaze sa direktnih 5040 redosleda."
    )

    return (
        result,
        weights,
        channel_mass
    )


# =====================================================================
# PROVERA QISKIT KVANTNE EVOLUCIJE
# =====================================================================

def check_quantum_evolution():

    config = CONFIGURATIONS[2]

    model = QuantumFisherYatesMemory(
        config
    )

    previous = np.zeros(
        N,
        dtype=np.uint8
    )

    observed = np.zeros_like(
        previous
    )

    previous[[0, 3, 8, 12, 17, 23, 30]] = 1

    observed[[2, 5, 9, 16, 22, 28, 38]] = 1

    phases = model.historical_phases(
        previous,
        observed
    )

    initial = np.zeros(
        TOTAL_DIMENSION,
        dtype=np.complex128
    )

    initial[ACTIVE_INDICES] = model.state

    diagonal = np.ones(
        TOTAL_DIMENSION,
        dtype=np.complex128
    )

    diagonal[ACTIVE_INDICES] = np.exp(
        1j * phases
    )

    circuit = QuantumCircuit(
        TOTAL_QUBITS
    )

    circuit.initialize(
        initial,
        list(range(TOTAL_QUBITS))
    )

    circuit.append(
        DiagonalGate(diagonal),
        list(range(TOTAL_QUBITS))
    )

    circuit.compose(
        model.mixer_circuit,
        inplace=True
    )

    direct = Statevector.from_instruction(
        circuit
    ).data

    model.update(
        previous,
        observed
    )

    overlap = abs(
        np.vdot(
            direct[ACTIVE_INDICES],
            model.state
        )
    )

    require(
        abs(overlap - 1.0) < 1.0e-8,
        "Kompajlirana memorija se ne slaze sa Qiskit kolom."
    )

    inactive = np.ones(
        TOTAL_DIMENSION,
        dtype=bool
    )

    inactive[ACTIVE_INDICES] = False

    require(
        np.max(
            np.abs(direct[inactive])
        ) < 1.0e-9,
        "Kvantno stanje napusta aktivni prostor."
    )


# =====================================================================
# PROVERA FISHER-YATES VEROVATNOCE
# =====================================================================

def check_fisher_yates():

    weights = np.array([
        0.03,
        0.07,
        0.10,
        0.14,
        0.16,
        0.20,
        0.12,
        0.18
    ])

    weights /= weights.sum()

    cardinality = 4

    total = 0.0

    for selected in itertools.combinations(
        range(len(weights)),
        cardinality
    ):

        direct = direct_unordered_probability(
            weights,
            selected
        )

        calculated = float(
            unordered_probability(
                weights[list(selected)],
                cardinality
            )[0]
        )

        require(
            math.isclose(
                direct,
                calculated,
                rel_tol=1.0e-10,
                abs_tol=1.0e-13
            ),
            "DP se ne slaze sa Fisher-Yates permutacijama."
        )

        total += calculated

    require(
        abs(total - 1.0) < 1.0e-10,
        "Fisher-Yates raspodela nije normalizovana."
    )


# =====================================================================
# PROVERA GORNJE GRANICE I GLOBALNOG MAP-a
# =====================================================================

def check_global_map():

    width = 11

    first = np.arange(
        1,
        width + 1,
        dtype=np.float64
    )

    second = np.array([
        4, 13, 5, 11, 3,
        8, 2, 14, 6, 9, 7
    ], dtype=np.float64)

    first /= first.sum()

    second /= second.sum()

    weights = np.stack((
        first,
        second
    ))

    channel_mass = np.array([
        0.43,
        0.57
    ])

    candidates = np.asarray(
        list(
            itertools.combinations(
                range(width),
                K
            )
        ),
        dtype=np.int64
    )

    exact = mixture_probability(
        weights,
        channel_mass,
        candidates
    )

    require(
        abs(exact.sum() - 1.0) < 1.0e-9,
        "Zajednicka raspodela nije normalizovana."
    )

    upper = (
        channel_mass[0]
        * probability_upper_bound(
            weights[0],
            candidates
        )
        +
        channel_mass[1]
        * probability_upper_bound(
            weights[1],
            candidates
        )
    )

    require(
        np.all(
            exact <= upper + 1.0e-12
        ),
        "Gornja granica nije ispravna."
    )

    allowed = allowed_rows(
        candidates
    )

    brute_best = float(
        exact[allowed].max()
    )

    result = exact_global_map(
        weights,
        channel_mass,
        batch_size=31
    )

    require(
        math.isclose(
            result.probability,
            brute_best,
            rel_tol=1.0e-10,
            abs_tol=1.0e-13
        ),
        "Globalni MAP nije tacan."
    )


# =====================================================================
# PROVERA HRONOLOGIJE
# =====================================================================

def check_causality():

    encoded = np.zeros(
        (32, N),
        dtype=np.uint8
    )

    for position in range(len(encoded)):

        indices = (
            np.arange(K)
            + position * 3
        ) % N

        encoded[position, indices] = 1

    changed = encoded.copy()

    changed[18:] = np.roll(
        changed[18:],
        5,
        axis=1
    )

    config = CONFIGURATIONS[2]

    first = run_sequence(
        encoded,
        config,
        0,
        31
    )

    second = run_sequence(
        changed,
        config,
        0,
        31
    )

    require(
        np.allclose(
            first.weights[:18],
            second.weights[:18],
            atol=1.0e-11,
            rtol=0.0
        ),
        "Buduci rezultat utice na predikciju."
    )

    require(
        np.max(
            np.abs(
                first.weights[19:]
                - second.weights[19:]
            )
        ) > 1.0e-12,
        "Kvantna memorija ignorise promenu istorije."
    )


# =====================================================================
# PROVERA GRANICNOG SLUCAJA
# =====================================================================

def check_boundary_case():

    weights = np.full(
        N,
        1.0 / N
    )

    probability = float(
        unordered_probability(
            weights[:K]
        )[0]
    )

    expected = (
        1.0 / math.comb(N, K)
    )

    require(
        math.isclose(
            probability,
            expected,
            rel_tol=1.0e-10,
            abs_tol=1.0e-16
        ),
        "Granicni Fisher-Yates slucaj nije ispravan."
    )


def run_internal_checks():

    check_quantum_evolution()

    check_fisher_yates()

    check_global_map()

    check_causality()

    check_boundary_case()


# =====================================================================
# REZULTATI
# =====================================================================

@dataclass
class DatasetResult:

    path: Path

    validation_nll: float

    test_nll: float

    combination: tuple

    probability: float

    weights: np.ndarray

    channel_mass: np.ndarray

    data_signature: str

    memory_signature: str


# =====================================================================
# JEDAN CSV
# =====================================================================

def process_dataset(path):

    print()

    print(
        path.name,
        flush=True
    )

    draws, encoded = load_csv(
        path
    )

    n = len(encoded) - 1

    train_end = int(
        n * TRAIN_FRACTION
    )

    validation_end = int(
        n * (
            TRAIN_FRACTION
            + VALIDATION_FRACTION
        )
    )

    require(
        0 < train_end < validation_end < n,
        "Neispravna hronoloska podela."
    )

    # =============================================================
    # 1. VALIDACIJA
    # =============================================================

    (
        configuration,
        validation_nll,
        validation_scores
    ) = select_configuration(
        encoded,
        draws,
        train_end,
        validation_end
    )

    print(
        f"VALIDACIJA | NLL {validation_nll:.8f}",
        flush=True
    )

    # =============================================================
    # 2. NEZAVISNI HRONOLOSKI TEST
    # =============================================================

    sequence = run_sequence(
        encoded,
        configuration,
        validation_end,
        n
    )

    test_targets = draws[
        validation_end + 1:
    ]

    test_nll = score_sequence(
        sequence,
        test_targets
    )

    print(
        f"TEST       | NLL {test_nll:.8f}",
        flush=True
    )

    # =============================================================
    # 3. ZAVRSNA KVANTNA MEMORIJA
    # =============================================================

    final_model = sequence.model

    require(
        final_model.transitions == n,
        "Nisu obradjeni svi istorijski prelazi."
    )

    # =============================================================
    # 4. NEXT
    # =============================================================

    result, weights, channel_mass = predict_next(
        final_model
    )

    print(
        "NEXT       | "
        + format_combination(
            result.combination
        ),
        flush=True
    )

    if DETAILS:

        print()

        print(
            f"Istorijska kola: {len(draws)}"
        )

        print(
            f"Istorijski prelazi: {n}"
        )

        print(
            f"History phase: {configuration.history_phase}"
        )

        print(
            f"Transition phase: {configuration.transition_phase}"
        )

        print(
            f"Mixing phase: {configuration.mixing_phase}"
        )

        print(
            f"Channel angle: {configuration.channel_angle}"
        )

        print(
            f"Quantum channel A: {channel_mass[0]:.12f}"
        )

        print(
            f"Quantum channel B: {channel_mass[1]:.12f}"
        )

        print(
            f"NEXT P: {result.probability:.14e}"
        )

        print(
            f"Pregledane kombinacije: {result.visited}"
        )

        print(
            f"Potpuno izracunate: {result.evaluated}"
        )

        print(
            f"Odsecene gornjom granicom: {result.pruned}"
        )

        print()

        print("VALIDACIONI PARAMETRI")

        for candidate, score in validation_scores:

            print(
                f"H={candidate.history_phase:.5f} | "
                f"T={candidate.transition_phase:.5f} | "
                f"M={candidate.mixing_phase:.5f} | "
                f"NLL={score:.10f}"
            )

    return DatasetResult(

        path=path,

        validation_nll=validation_nll,

        test_nll=test_nll,

        combination=result.combination,

        probability=result.probability,

        weights=weights.copy(),

        channel_mass=channel_mass.copy(),

        data_signature=make_signature(
            encoded
        ),

        memory_signature=make_signature(
            final_model.state,
            weights,
            channel_mass
        )

    )


# =====================================================================
# PROVERA ISTIH NEXT REZULTATA
# =====================================================================

def verify_duplicate_predictions(results):

    for first, second in itertools.combinations(
        results,
        2
    ):

        if first.combination != second.combination:
            continue

        print()

        print("PROVERA ISTOG NEXT REZULTATA")

        print(first.path.name)

        print(second.path.name)

        if first.data_signature == second.data_signature:

            print("Identicni ulazni podaci.")

            continue

        if first.memory_signature == second.memory_signature:

            print(
                "Upozorenje: razliciti ulazi daju identicnu memoriju."
            )

            continue

        difference = float(
            np.max(
                np.abs(
                    first.weights
                    - second.weights
                )
            )
        )

        channel_difference = float(
            np.max(
                np.abs(
                    first.channel_mass
                    - second.channel_mass
                )
            )
        )

        if (
            difference < 1.0e-12
            and channel_difference < 1.0e-12
        ):

            print(
                "Upozorenje: prakticno identicne raspodele."
            )

            continue

        if (
            np.max(np.ptp(first.weights, axis=1)) < 1.0e-12
            or np.max(np.ptp(second.weights, axis=1)) < 1.0e-12
        ):

            print(
                "Upozorenje: degenerisana Fisher-Yates raspodela."
            )

            continue

        selected = np.asarray(
            first.combination,
            dtype=np.int64
        ) - 1

        first_check = float(
            mixture_probability(
                first.weights,
                first.channel_mass,
                selected
            )[0]
        )

        second_check = float(
            mixture_probability(
                second.weights,
                second.channel_mass,
                selected
            )[0]
        )

        require(
            math.isclose(
                first_check,
                first.probability,
                rel_tol=1.0e-9,
                abs_tol=1.0e-16
            ),
            "Pogresna masa prvog NEXT rezultata."
        )

        require(
            math.isclose(
                second_check,
                second.probability,
                rel_tol=1.0e-9,
                abs_tol=1.0e-16
            ),
            "Pogresna masa drugog NEXT rezultata."
        )

        print(
            "Razlicite kvantne memorije daju isti MAP maksimum."
        )






# =====================================================================
# MAIN
# =====================================================================

def main():

    print(LINE)

    print("Quantum Fisher-Yates V1")

    print("Qiskit 7 Qubits | Dual Quantum Memory")

    print("Weighted Selection Without Replacement")

    print("5040 Orderings | Exact Global MAP")

    print(LINE, flush=True)

    files = FILES

    if RUN_INTERNAL_CHECKS:

        run_internal_checks()

    results = []

    for path in files:

        results.append(
            process_dataset(path)
        )

    verify_duplicate_predictions(
        results
    )

    print()

    print(LINE)


if __name__ == "__main__":

    main()



"""
==================================================================
Quantum Fisher-Yates V1
Qiskit 7 Qubits | Dual Quantum Memory
Weighted Selection Without Replacement
5040 Orderings | Exact Global MAP
==================================================================

loto7_4740_k101.csv
VALIDACIJA | NLL 16.54991401
TEST       | NLL 16.55298055
NEXT       | 08 20 21 22 26 28 30

loto7_4740_k101_loto_2992.csv
VALIDACIJA | NLL 16.55218330
TEST       | NLL 16.57235284
NEXT       | 01 02 03 05 07 09 20

loto7_4740_k101_loto_plus_1748.csv
VALIDACIJA | NLL 16.54872694
TEST       | NLL 16.54668820
NEXT       | 02 04 13 15 27 35 36

==================================================================
"""



"""
Sekvencijalni izbor bez vraćanja iz skupa koji se postepeno smanjuje.
- Kvantna memorija istorijskih prelaza.
- Qiskit superpozicija mogućih zamena.
- Sedam uzastopnih izbora iz 39, 38, 37, 36, 35, 34 i 33 dostupna broja.
- Bornove verovatnoće određuju izbore bez slučajnog uzorkovanja.
- Zajednička raspodela neuređene sedmorke.
Čuvam osnovni mehanizam Fisher-Yates algoritma. 


Quantum verzija bez klasičnog ML prediktora. 
Qiskit evolucija određuje amplitude izbora bez vraćanja. 
Verovatnoća svake sedmorke obuhvata svih 5.040 mogućih redosleda.


Kvantni deo obuhvata memoriju, istorijske fazne operacije, interferenciju i Bornove verovatnoće oba kanala. 
Klasični deo egzaktno računa ponderisani Fisher-Yates izbor bez vraćanja, validaciju i globalni MAP. 
Nema klasičnog ML prediktora.

Pri skoro jednakim amplitudama globalna pretraga može biti sporija. 
Memorijska potrošnja ograničena je blokovskom obradom kandidata.
"""
