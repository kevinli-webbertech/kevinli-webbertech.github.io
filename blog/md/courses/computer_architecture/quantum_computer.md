# Quantum Computer

## What is Quantum computing

* Quantum vs Classic Computer

A classical computer and a quantum computer look similar on the outside, both are built from chips, wiring, and logic gates, but the real difference is in what happens inside those gates.

![Quantum_Computer](../../../images/computer_architecture/Quantum_Computer.png)

Both uses chips and logic gates,

![alt text](../../../images/computer_architecture/Quantum_chip.png)

Classic computer relies on 0,1 for state, either 0 or 1. While quantum can have both used at the same time.

![VonNeuman0_1](../../../images/computer_architecture/VonNeuman0_1.png)

A classical bit is forced to settle on a single value, 0 or 1, the instant it is read. A **qubit** is different: left undisturbed, it can hold a weighted combination of both values at once.

* Quibits

![alt text](../../../images/computer_architecture/qubits.png)

* Superposition

This "both at once" behavior is called **superposition**. Picture a coin spinning in the air: mid-spin it is neither clearly heads nor tails, it is a mix of both possibilities, and only when it lands (is "measured") does it settle on one definite outcome. A qubit behaves the same way, existing as a combination of `|0>` and `|1>` until the moment it is measured.

![alt text](../../../images/computer_architecture/superposition.png)

How this superposition is working?

![alt text](../../../images/computer_architecture/superposition1.png)

When many qubits are linked together, a register of *n* qubits can represent all 2^n possible combinations of 0s and 1s at the same time, instead of one value at a time the way a classical register does, which is why quantum computers can, in principle, solve certain problems much faster than classical computers.

![alt text](../../../images/computer_architecture/superposition2.png)

![alt text](../../../images/computer_architecture/superposition3.png)

![alt text](../../../images/computer_architecture/superposition4.png)

Superposition alone isn't enough, though: qubits also need to stay linked to one another, no matter how far apart they are physically, so that acting on one can influence the state of the rest of the system. That link is called **quantum entanglement**, and it is what lets a quantum computer treat an entire register of qubits as one coordinated resource.

![alt text](../../../images/computer_architecture/superposition5.png)

![alt text](../../../images/computer_architecture/quantum_entanglement.png)

Walking up to an actual quantum computer makes this tangible: instead of a desktop tower, you find an elaborate, chandelier-like apparatus of gold-plated plates, coaxial cabling, and cooling stages stacked one above another, closer to a science-fiction prop than a PC.

![alt text](../../../images/computer_architecture/quantum1.png)

![alt text](../../../images/computer_architecture/quantum2.png)

![alt text](../../../images/computer_architecture/quantum3.png)

![alt text](../../../images/computer_architecture/quantum4.png)

![alt text](../../../images/computer_architecture/quantum5.png)

![alt text](../../../images/computer_architecture/quantum6.png)

* Quantum + Virtualization

But it isn't fiction. Quantum computers in various forms have existed for several years, and a few companies already run operational machines that can be reached and programmed remotely over a network, the same way a classical virtual machine can.

![alt text](../../../images/computer_architecture/quantum_virtualization.png)

![alt text](../../../images/computer_architecture/quantum_virtualization1.png)

![alt text](../../../images/computer_architecture/quantum_virtualization2.png)

* Google's quantum processor

A landmark moment for the field came in October 2019, when Google announced that its **Sycamore** processor had achieved "**quantum supremacy**", completing a specific calculation much faster and more efficiently than the most powerful classical supercomputer could.

![alt text](../../../images/computer_architecture/google_quantum.png)

![alt text](../../../images/computer_architecture/sycamore_processor.png)

![alt text](../../../images/computer_architecture/quantum_faster.png)

That claim meant quantum computers could now surpass classical machines on specific tasks "by leaps and bounds," executing operations classical computers simply cannot.

![alt text](../../../images/computer_architecture/quantum_faster1.png)

**Companies are doing quantum research**

That progress pushed the rest of the industry to accelerate its own quantum research.

* Google
* Microsoft
* IBM
* China...

Microsoft, IBM, a wave of startups, and national programs such as China's are all intensifying their quantum research in pursuit of even greater results.

![alt text](../../../images/computer_architecture/other_quantum_companies.png)

**Quantum Cloud**

Since most organizations can't build or maintain a quantum computer themselves, large providers increasingly expose quantum hardware the same way they expose classical compute: as a cloud service that researchers and developers can submit jobs to remotely.

* Private cloud
* public cloud, Virtual machines connect to the quantum server
* OS for the quantum computers
* Software for the quantum computers

![quantum_cloud](../../../images/computer_architecture/quantum_cloud.png)

Once the full potential of quantum computers is realized, it is expected to herald a world of truly unimaginable applications.

![quantum_cloud1](../../../images/computer_architecture/quantum_cloud1.png)

![quantum_cloud2](../../../images/computer_architecture/quantum_cloud2.png)

One field expected to benefit the most is **artificial intelligence**, since the immense computational capacity of quantum computers can greatly enhance the large-scale search and optimization that AI workloads rely on.

![quantum_cloud3](../../../images/computer_architecture/quantum_cloud3.png)

Industry watchers, including an NSA official quoted in the press, have predicted that practical, cloud-based quantum computing could arrive within three to five years, a sign of how quickly dilution refrigerators like the one below, photographed inside AWS's quantum networking lab, are maturing.

![quantum_cloud4](../../../images/computer_architecture/quantum_cloud4.png)

This is already starting to happen. Oxford Quantum Circuits, for instance, has installed a quantum computer inside one of Equinix's IBX data centers in Tokyo so it can be reached the same way any other cloud resource is.

![quantum_computer_japan](../../../images/computer_architecture/quantum_computer_japan.png)

IBM has likewise been showcasing full-scale models of its IBM Quantum System One at public briefings, a sign that quantum hardware is moving from research labs into commercial, cloud-facing deployments.

![quantum_computer_ibm](../../../images/computer_architecture/quantum_computer_ibm.png)

**Quantum Processor**

Despite the elaborate refrigeration and wiring surrounding it, the actual quantum processing unit (QPU) at the heart of the machine is tiny. The picture below is IBM's seven-qubit device, small enough to rest in the palm of a hand, a reminder of how much qubit density still needs to grow before processors with millions of qubits become a reality.

![IBM_7_qubts](../../../images/computer_architecture/IBM_7_qubts.png)

**Quantum products**

That QPU still has to be wired into the rest of the refrigerator, which is where chip carriers come in. Quantum Machines' QCage product line is a sample-holder system built for exactly this job: the compact QCage.24 supports up to 10 qubits over 24 embedded, low-loss coplanar transmission lines, while the larger QCage.64 scales up to 30 qubits.

![QPU_Chip_Carrier](../../../images/computer_architecture/QPU_Chip_Carrier.png)

Its tagline sums up the goal well, "microwave packaging with minimal losses and decoherence," since any signal loss or stray noise picked up on the way to the chip can disturb a fragile qubit state before it is even measured.

![QPU_Chip_Carrier1](../../../images/computer_architecture/QPU_Chip_Carrier1.png)

**Bloch sphere representation of a qubit**

All of this hardware exists to preserve and manipulate a qubit's state, which is usually visualized with the **Bloch sphere**. The north and south poles represent the pure classical states `|0>` and `|1>`, while any other point on the sphere's surface represents a superposition `|psi> = alpha|0> + beta|1>`, partway between the two.

![Bloch_sphere1](../../../images/computer_architecture/Bloch_sphere1.png)

## Quantum Entanglement (Quantum Mechanics)

This section turns to the physics underneath entanglement. Quantum objects such as electrons don't behave like solid little balls, they behave like spread-out waves, which is what lets them exist in a **superposition** of two states or positions at once.

![quantum_mechanics1](../../../images/computer_architecture/quantum_mechanics1.png)

That spread-out-ness is tied directly to the **Heisenberg uncertainty principle**, `Δx·Δp ≥ h/4π`, named after German physicist Werner Heisenberg: it says the universe itself conspires to stop us from ever knowing every detail, such as exact position and momentum, of a quantum object at the same time.

![quantum_mechanics2](../../../images/computer_architecture/quantum_mechanics2.png)

![quantum_mechanics3](../../../images/computer_architecture/quantum_mechanics3.png)

Entanglement is the other key ingredient. Albert Einstein famously, and skeptically, described it as **"spooky action at a distance"**: two entangled particles each lack a definite state of their own, yet measuring one instantly reveals the state of the other, no matter how far apart they are.

![quantum_mechanics4](../../../images/computer_architecture/quantum_mechanics4.png)

![quantum_mechanics5](../../../images/computer_architecture/quantum_mechanics5.png)

As physicist Erwin Schrödinger put it, entanglement is "the characteristic trait of quantum mechanics that enforces its entire departure from classical lines of thought," because entangled electrons are forced by conservation of angular momentum to always have opposite spins.

![quantum_mechanics7](../../../images/computer_architecture/quantum_mechanics7.png)

![quantum_mechanics8](../../../images/computer_architecture/quantum_mechanics8.png)

This matters well beyond theory: entangled qubits and quantum encoding are also the foundation of quantum cryptography, a technology that is quickly moving from the lab into everyday use.

![quantum_mechanics9](../../../images/computer_architecture/quantum_mechanics9.png)

If a pair of electrons is entangled so their spins always point in opposite directions, finding electron 1 with spin up tells you electron 2 must have spin down, and vice versa, the two spins are said to be **correlated**.

![quantum_mechanics10](../../../images/computer_architecture/quantum_mechanics10.png)

![quantum_mechanics11](../../../images/computer_architecture/quantum_mechanics11.png)

A useful analogy is a pair of gloves shipped in two separate boxes: if one glove turns out to be right-handed, the other must be left-handed, and you only find out which is which once you open ("measure") one of the boxes.

![quantum_mechanics12](../../../images/computer_architecture/quantum_mechanics12.png)

but we don't know which is up and which is down, but if we measure to know one is up , and the other is down,

Now imagine entangling two electrons this way and firing them in opposite directions, one staying on Earth and the other sent 100 light-years away, they remain entangled across that entire distance.

![alt text](../../../images/computer_architecture/quantum_mechanics13.png)

If we measure the Earth-bound electron and find it spin-up, we instantly know the distant electron must be spin-down, even though no signal had time to travel between them.

![alt text](../../../images/computer_architecture/quantum_mechanics14.png)

Crucially, this isn't just a case of "we didn't know the answer until we looked." Quantum mechanics says there is genuinely no definite answer for either electron's spin until the moment one of them is measured.

![alt text](../../../images/computer_architecture/quantum_mechanics15.png)

The classic experimental evidence for this comes from the **double-slit experiment**, firing particles at a barrier with two slits and watching what builds up on a screen behind it.

![alt text](../../../images/computer_architecture/quantum_mechanics16.png)

So long as you don't check which slit any individual particle passed through, the result is an interference pattern, exactly what a spread-out wave able to pass through both slits at once would produce.

![alt text](../../../images/computer_architecture/quantum_mechanics17.png)

The moment you try to detect which slit a particle actually went through, however, that interference pattern collapses into two simple clumps: the particle snaps into one definite, localized position, the same way a measured qubit snaps to a 0 or a 1.

![alt text](../../../images/computer_architecture/quantum_mechanics18.png)

This apparent conflict between "no definite state until measured" and everyday intuition is exactly what troubled Albert Einstein, Boris Podolsky, and Nathan Rosen in 1935; their joint thought experiment is still known today as the **EPR paradox**, after the initials of their names.

![alt text](../../../images/computer_architecture/quantum_mechanics19.png)

# How quantum works

This final set of slides, drawn from a university lecture on quantum computing, works through the math behind qubits and shows how it maps onto real circuits.

A **quantum register** of *n* qubits can store a superposition of all 2^n classical bit patterns simultaneously, each weighted by its own complex coefficient.

![alt text](../../../images/computer_architecture/quantum_formula1.png)

The scale escalates fast: a register of just 300 qubits would need 2^300 (about 10^90) coefficients, more than the estimated number of atoms in the observable universe (fewer than 10^82), and vastly more than the world's entire classical data storage capacity (fewer than 10^21 bytes) could ever hold.

![alt text](../../../images/computer_architecture/quantum_formula2.png)

That same superposition is what gives rise to **quantum parallelism**: because quantum mechanics is linear, applying a function `f` to a superposition of inputs produces the superposition of all of the individual outputs, in effect evaluating `f` on every possible input in one step.

![alt text](../../../images/computer_architecture/quantum_formula3.png)

The catch is **measurement**. Reading out a qubit forces its state to collapse to a single classical outcome: a qubit `|psi> = alpha|0> + beta|1>` collapses to `|0>` with probability `|alpha|^2` and to `|1>` with probability `|beta|^2`, so you can compute on every input at once but only ever read off one answer.

![alt text](../../../images/computer_architecture/quantum_formula4.png)

Multi-qubit states can be **unentangled**, meaning the combined state factors apart into an independent state for each qubit, or **entangled**, like the Bell state `|Phi+> = (|00> + |11>)/sqrt(2)`, which cannot be written as a simple product of two separate single-qubit states. Entangled states like this are the workhorse behind quantum algorithms and quantum communication protocols.

![alt text](../../../images/computer_architecture/quantum_formula5.png)

![alt text](../../../images/computer_architecture/quantum_formula6.png)

This is the formal version of "spooky action at a distance": two electrons entangled here on Earth remain entangled even if one is carried 100 light-years away, and measuring one still instantly fixes the state of the other.

![alt text](../../../images/computer_architecture/quantum_formula7.png)

![alt text](../../../images/computer_architecture/quantum_formula8.png)

**Quantum gates** manipulate a qubit's state, visualized as rotating its vector on the Bloch sphere; in practice a gate is often just a carefully timed laser or microwave pulse. Some gates have classical counterparts, such as the NOT (X) gate or the two-qubit XOR/CNOT gate, while others, like the Hadamard gate used to create superposition, have no classical equivalent at all.

![alt text](../../../images/computer_architecture/quantum_formula9.png)

The CNOT (XOR) gate is also the standard way to create entanglement: it flips its target qubit only when its control qubit is 1.

![alt text](../../../images/computer_architecture/quantum_formula10.png)

For example, applying a Hadamard gate to qubit A puts it into an equal superposition of `|0>` and `|1>`, and a subsequent CNOT gate controlled by A then entangles it with qubit B, producing the Bell state `(|0>_A|0>_B + |1>_A|1>_B)/sqrt(2)`.

![alt text](../../../images/computer_architecture/quantum_formula11.png)

Chaining gates together like this forms a **quantum circuit**, a sequence of unitary operations applied to an initial state and ending in a measurement; because every gate must be reversible (shown here alongside the classical, non-reversible NAND gate for comparison), the whole computation, aside from that final measurement, can in principle be run backward.

![alt text](../../../images/computer_architecture/quantum_formula12.png)

Because qubits are so fragile, real quantum computers also need **quantum error correction**. The bit-flip code shown below protects a single logical qubit `|psi> = alpha|0> + beta|1>` by spreading its information redundantly across three physical qubits, so that if noise accidentally flips one of them, the error can still be detected and corrected without destroying the original superposition.

![alt text](../../../images/computer_architecture/quantum_formula13.png)

Finally, the lecture ties the theory to practice with the **Deutsch algorithm**, one of the first algorithms to demonstrate a genuine quantum speed-up, implemented and run live on IBM's IBM-Q cloud quantum computer.

![alt text](../../../images/computer_architecture/quantum_formula14.png)

Deutsch's problem asks whether a black-box Boolean function `f: {0,1} -> {0,1}` is **constant** (same output for both inputs) or **balanced** (different output for each input). Classically this takes two evaluations, `f(0)` and `f(1)`, but the quantum version answers the question with a single evaluation of `f`, thanks to the same superposition and parallelism described earlier on this page.

![alt text](../../../images/computer_architecture/quantum_formula15.png)

![alt text](../../../images/computer_architecture/quantum_formula16.png)

### Ref

- https://www.youtube.com/watch?v=B3U1NDUiwSA
- https://www.youtube.com/watch?v=unb_yoj1Usk
- https://en.wikipedia.org/wiki/Quantum_computing