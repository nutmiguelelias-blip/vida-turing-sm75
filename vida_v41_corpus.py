"""
vida_v41_corpus.py - Corpus de calibracion offline limpio para VIDA-Turing v0.4.1:
128 pasajes diversos (>= 128 tokens reales cada uno -> 16,384 tokens sin repeticion ni padding),
divididos en 8 dominios balanceados (EN/ES prosa tecnica, codigo multi-lenguaje, matematicas,
ciencias naturales, dialogos Q&A EN/ES, economia/historia/narrativa).

Incluye verificacion programatica estricta de 0 solapamientos de 4-gramas contra:
  1) Los 4 prompts oficiales de vida_turing_v3.py
  2) Los 16 pasajes held-out de artifacts/qwen35_heldout_ref_cache.pt
"""

from __future__ import annotations

import os
import re
from typing import Sequence

import torch


CORPUS_PART_1: list[str] = [
    # =========================================================================
    # Domain 1: Systems, OS, Compilers, Databases, Networking (16 passages, EN)
    # =========================================================================
    (
        "A relational database query optimizer transforms a declarative SQL statement into a physical execution plan "
        "by estimating table cardinalities, index selectivity, and join ordering costs across candidate access paths. "
        "When histogram statistics grow stale after bulk ingestion, the planner can underestimate intermediate row counts "
        "and choose a nested loop join over a partitioned hash join, causing random disk reads to spike dramatically "
        "under concurrent traffic. Modern engines mitigate plan regression through runtime feedback loops, adaptive "
        "memory grants, and vectorized column-batch execution that keeps tight inner loops resident inside L1 and L2 "
        "processor caches while amortizing tuple dispatch overhead across thousands of records per operator call."
    ),
    (
        "Modern operating systems rely on hierarchical virtual memory page tables and hardware translation lookaside "
        "buffers to isolate user processes while presenting each application with a contiguous linear address space. "
        "Whenever a memory access misses the TLB, the hardware page walker traverses four or five levels of radix tables "
        "in DRAM, adding dozens of cycles of stall latency before the load can retire. Large-memory workloads such as "
        "in-memory analytics and graph engines reduce this address-translation tax by mapping hot regions with two-megabyte "
        "or one-gigabyte huge pages, trading modest internal fragmentation for drastically higher TLB reach and fewer "
        "page-walk cache misses across NUMA sockets."
    ),
    (
        "In optimizing compilers, static single assignment form enforces the invariant that every virtual variable is "
        "defined at exactly one static program point inside the intermediate representation. Inserting phi instructions "
        "at dominance frontiers where control-flow paths merge makes def-use chains explicit and sparse, unlocking fast "
        "algorithms for conditional constant propagation, global value numbering, loop-invariant code motion, and dead "
        "store elimination. Once mid-level passes finish simplifying the control-flow graph, the instruction selector "
        "tiles target machine operations and a graph-coloring or linear-scan allocator maps live ranges onto architectural "
        "registers while inserting minimal spill and reload traffic around high-pressure call sites."
    ),
    (
        "Transport-layer congestion control regulates the rate at which endpoints inject packets into a shared routed "
        "network without central coordination. Classic loss-based algorithms such as Reno and CUBIC probe upward until "
        "bottleneck router buffers overflow and drop packets, which inflates queueing delay and harms interactive flows "
        "sharing the same access link. Delay-sensitive and rate-paced controllers instead track round-trip time gradients "
        "and estimated delivery bandwidth, deliberately pacing packet bursts so standing queues stay shallow. Deploying "
        "explicit congestion notification marks alongside fair-queueing schedulers allows flows to back off smoothly "
        "before tail drops trigger costly retransmission timeouts."
    ),
    (
        "Distributed consensus protocols such as Raft decompose fault-tolerant state-machine replication into leader "
        "election, log replication, and safety invariants so engineers can audit failure modes systematically. Every "
        "committed log entry is guaranteed to survive future leadership transitions because candidates must possess a log "
        "at least as up to date as a strict majority quorum of voting nodes before receiving votes. Production clusters "
        "further optimize steady-state throughput with pipelined append RPCs, batch fsync group commits, read leases "
        "backed by monotonic hardware clocks, and periodic log compaction snapshots that bound restart recovery time "
        "after disk replacement or network partitions."
    ),
    (
        "Log-structured merge trees accelerate write-intensive storage engines by converting random key updates into "
        "sequential appends inside an in-memory sorted memtable backed by a write-ahead log. Once the memtable fills, "
        "it freezes and flushes asynchronously to disk as an immutable sorted string table organized into compressed "
        "data blocks with a sparse index footer. Background compaction threads continuously merge overlapping key ranges "
        "across levels, reclaiming overwritten versions and deletion tombstones while controlling space and write "
        "amplification. Per-file Bloom filters and partitioned index caches eliminate unnecessary disk seeks during point "
        "lookups for absent keys."
    ),
    (
        "Garbage collectors in managed runtimes balance allocation throughput, pause latency, and heap footprint across "
        "widely different server workloads. Generational collectors exploit the empirical weak generational hypothesis "
        "that most newly allocated objects become unreachable quickly, scavenging compact nursery regions frequently "
        "with bump-pointer allocation and fast copying passes. Long-lived objects promoted into tenured space are traced "
        "concurrently by background marker threads using write barriers or colored pointers that maintain snapshot-at-the-"
        "beginning consistency while application mutators keep serving requests with sub-millisecond tail pause times."
    ),
    (
        "Cryptographic hash functions map arbitrary-length byte sequences into fixed-size digests designed to resist "
        "first-preimage, second-preimage, and collision attacks even against adversaries with vast compute budgets. "
        "Merkle hash trees arrange chunk digests hierarchically so a constrained client can verify membership of a single "
        "record inside a multi-terabyte ledger using only a logarithmic authentication path of sibling hashes up to a "
        "trusted root digest. In modern authenticated encryption suites, keyed hash constructions and polynomial MACs "
        "pair confidentiality with tamper detection so forged ciphertexts are rejected immediately before decryption "
        "results ever reach application parsers."
    ),
    (
        "Out-of-order superscalar processor cores extract instruction-level parallelism from sequential binaries by "
        "decoding machine instructions into micro-operations and renaming architectural registers onto a much larger "
        "physical register file. Renaming eliminates false write-after-read and write-after-write dependencies so "
        "independent arithmetic chains can issue out of order from reservation stations as soon as source operands arrive. "
        "Aggressive branch predictors steer speculative fetch streams deep past unresolved conditionals, while a reorder "
        "buffer enforces precise exception semantics by committing results strictly in original program order and "
        "flushing speculative state cleanly whenever a branch misprediction is detected."
    ),
    (
        "Container orchestration systems schedule stateless microservices and stateful storage replicas across clusters "
        "of commodity hosts according to declared resource requests, anti-affinity rules, topology spread constraints, "
        "and health probes. Declarative control loops continuously reconcile desired cluster specifications against live "
        "telemetry reported by node agents, automatically rescheduling evicted pods, scaling horizontal replica sets "
        "from request-latency metrics, and draining hosts gracefully before kernel maintenance. Network policies enforced "
        "via eBPF packet filters provide fine-grained east-west traffic isolation without imposing heavyweight sidecar "
        "proxy hops on every internal socket."
    ),
    (
        "Event-driven network servers multiplex tens of thousands of concurrent client connections onto a small pool of "
        "worker threads using non-blocking sockets and kernel readiness interfaces such as epoll, kqueue, or io_uring. "
        "Rather than blocking a thread per connection and paying steep stack memory and context-switch penalties, each "
        "event loop advances finite state machines only when descriptors become readable or writable. Disciplined "
        "backpressure is essential in this architecture: when slow downstream consumers fall behind fast upstream "
        "producers, the server must pause socket reads and enforce bounded queue watermarks to avoid unbounded heap "
        "growth and cascading out-of-memory kills."
    ),
    (
        "Content-addressed version control systems store repository history as an immutable directed acyclic graph of "
        "blobs, directory trees, and commit objects keyed by cryptographic digests. Creating a branch costs only writing "
        "a forty-byte reference pointer, enabling developers to isolate experimental workstreams cheaply and switch "
        "contexts instantaneously. During integration, recursive three-way merge algorithms locate the lowest common "
        "ancestor commit, reconcile non-overlapping hunks deterministically, and isolate true textual conflicts for "
        "human inspection. Packfile delta compression groups similar object versions together to keep clone transfers "
        "and local disk footprints compact over decades of active commits."
    ),
    (
        "Non-volatile memory express solid-state drives connect directly to host PCI Express lanes and replace legacy "
        "single-queue disk interfaces with tens of thousands of lock-free submission and completion queues mapped to "
        "individual CPU cores. Internally, the flash translation layer maps logical block addresses across parallel NAND "
        "channels and dies while running wear leveling, bad-block retirement, and background garbage collection on erase "
        "blocks. Because flash pages cannot be overwritten in place without first erasing a much larger block, aligning "
        "application write stripes and passing trim hints allows the drive controller to sustain predictable write "
        "latency and extend endurance over years of heavy duty."
    ),
    (
        "Hardware cache coherence protocols keep private L1 and L2 caches consistent across multi-core processors when "
        "threads read and mutate shared memory structures concurrently. Under a MESI or MOESI protocol, every sixty-four-"
        "byte cache line transitions between modified, exclusive, shared, and invalid states via snooping or directory "
        "messages whenever a core requests ownership for a store. False sharing occurs when unrelated variables updated "
        "by separate threads happen to occupy the same cache line, causing continuous ping-pong invalidations across "
        "interconnect links; padding hot per-thread counters to separate cache-line boundaries frequently yields "
        "multi-fold speedups in lock-free concurrent queues."
    ),
    (
        "Domain Name System resolution translates human-readable hostnames into routable IP addresses through a globally "
        "distributed hierarchy of root servers, top-level domain registries, and authoritative zone operators. Recursive "
        "resolvers cache answers according to time-to-live headers to absorb repeated lookups locally and shield upstream "
        "authoritative infrastructure from traffic surges. DNSSEC adds cryptographic signatures over resource record sets "
        "chained back to a root trust anchor so resolvers can detect cache poisoning and forged responses, while encrypted "
        "transports such as DNS over TLS and DNS over HTTPS protect stub-to-resolver queries from passive eavesdropping "
        "and tampering on untrusted wireless access networks."
    ),
    (
        "Observability pipelines in large-scale distributed services correlate structured logs, high-cardinality metrics, "
        "and end-to-end distributed traces so on-call engineers can localize latency regressions rapidly across dozens "
        "of downstream RPC boundaries. Propagating compact trace context headers through HTTP requests and message queue "
        "envelopes reconstructs causal span trees that expose lock contention, retry storms, and fan-out amplification. "
        "Tail-based sampling collectors buffer traces briefly in memory to retain every anomalous error and high-latency "
        "outlier while discarding routine healthy traffic, keeping storage bills manageable without blinding incident "
        "responders during partial regional brownouts."
    ),

    # =========================================================================
    # Domain 2: Spanish Science, Engineering, History, Law, Ecology (16 passages, ES)
    # =========================================================================
    (
        "La arquitectura bioclimatica aprovecha la orientacion solar, la inercia termica de los muros portantes y la "
        "ventilacion cruzada natural para reducir drásticamente la demanda energetica de los edificios sin sacrificar el "
        "confort interior durante las estaciones extremas. Al calcular con precision la profundidad de los aleros segun "
        "la latitud geografica y el angulo cenital del sol, las fachadas bloquean la radiacion estival intensa mientras "
        "permiten la ganancia termica directa en los meses frios de invierno. Complementar estos criterios pasivos con "
        "aislamiento continuo libre de puentes termicos, vidrios de baja emisividad y patios vegetados transforma la "
        "envolvente construida en un regulador microclimatico silencioso y duradero."
    ),
    (
        "Durante el siglo diecinueve, la expansion acelerada de las redes ferroviarias transformo profundamente tanto el "
        "comercio interior como la concepcion cotidiana del tiempo civil en Europa y America. Antes del ferrocarril, cada "
        "ciudad regulaba sus relojes publicos segun el mediodia solar local, generando diferencias de varios minutos entre "
        "localidades separadas por menos de cien kilometros. La exigencia tecnica de coordinar cruces de trenes en vias "
        "unicas y publicar itinerarios confiables impulso primero la hora ferroviaria nacional y desemboco finalmente en "
        "la conferencia internacional que establecio los veinticuatro husos horarios estandarizados basados en el meridiano "
        "de Greenwich."
    ),
    (
        "En ingenieria hidraulica, el diseno seguro de canales abiertos y obras de drenaje pluvial exige equilibrar la "
        "pendiente longitudinal del terreno, la rugosidad hidraulica del revestimiento y el caudal maximo asociado a "
        "tormentas con periodos de retorno seculares. La formula empirica de Manning permite calcular la velocidad media "
        "y el tirante normal del flujo en regimen uniforme, identificando zonas donde la fuerza tractiva sobre el fondo "
        "podria iniciar procesos de socavacion progresiva. Cuando el terreno impone pendientes fuertes, los proyectistas "
        "intercalan disipadores de energia, cuencos amortiguadores o caidas escalonadas para proteger los taludes y "
        "evitar fallas estructurales aguas abajo."
    ),
    (
        "La fermentacion artesanal del pan de masa madre descansa sobre un consorcio microbiano estable formado por "
        "levaduras silvestres tolerantes a la acidez y bacterias lacticas presentes de manera natural en la cascara del "
        "cereal. Mientras las levaduras metabolizan azucares simples liberando dioxido de carbono que infla la matriz "
        "viscoelastica de gluten, las bacterias producen acido lactico y acido acetico en proporciones controlables "
        "mediante la temperatura y la hidratacion. Esta acidificacion gradual degrada parcialmente los fitatos de la "
        "harina integral, mejora la biodisponibilidad de minerales esenciales, retrasa el enmohecimiento sin conservantes "
        "sinteticos y genera un perfil aromatico complejo durante el horneado."
    ),
    (
        "Los bosques mesofilos de montana, conocidos popularmente como bosques nublados, cumplen una funcion hidrologica "
        "insustituible al actuar como condensadores vivos de la humedad transportada por los vientos humedos ascendentes. "
        "A traves de millones de hojas, musgos colgantes y bromelias epifitas, el dosel intercepta gotas microscopicas de "
        "niebla incluso en semanas sin lluvia convectiva, canalizando esa precipitacion horizontal hacia suelos volcanicos "
        "profundos y esponjosos. Esta recarga lenta mantiene caudales base regulares en manantiales y rios de ladera "
        "que abastecen de agua potable y riego a poblaciones agricolas situadas cientos de metros mas abajo."
    ),
    (
        "En derecho mercantil comparado, los contratos internacionales de suministro industrial a largo plazo incorporan "
        "clausulas detalladas de revision de precios vinculadas a indices publicos de materias primas, energias y fletes "
        "maritimos para distribuir equitativamente el riesgo macroeconomico. Asimismo, las partes suelen redactar clausulas "
        "escalonadas de resolucion de controversias que obligan primero a negociaciones ejecutivas directas y luego a una "
        "mediacion tecnica asistida por peritos independientes antes de activar un tribunal arbitral. Este diseno procesal "
        "preserva la continuidad operativa de cadenas productivas complejas y evita litigios prolongados que destruyen "
        "valor comercial para ambos contratantes."
    ),
    (
        "La metalurgia fisica moderna ajusta las propiedades mecanicas de los aceros estructurales y de herramientas "
        "combinando cuidadosamente elementos aleantes como cromo, molibdeno y vanadio con curvas precisas de calentamiento "
        "y enfriamiento controlado. Al austenitizar la pieza por encima de su temperatura critica y someterla a un temple "
        "rapido en aceite o sal fundida, la transformacion difusional se inhibe y emerge martensita de altisima dureza "
        "pero fragil en estado bruto. Un revenido posterior a temperatura intermedia precipita carburos finamente "
        "dispersos y alivia tensiones residuales internas, logrando un compromiso optimo entre resistencia al desgaste "
        "superficial y tenacidad frente a cargas de impacto ciclico."
    ),
    (
        "En la literatura hispanoamericana del siglo veinte, la cronica periodistica de largo aliento opero como un "
        "territorio hibrido donde la verificacion documental convivio con estrategias estilisticas heredadas de la novela "
        "realista y el ensayo filosofico. Cronistas de diversas capitales aprovecharon la observacion minuciosa de mercados, "
        "estaciones de autobuses, talleres vecinales y archivos judiciales para iluminar procesos historicos complejos "
        "como la urbanizacion acelerada y las migraciones internas. Al dar protagonismo a voces habitualmente marginadas "
        "de los informes oficiales, el genero renovo el lenguaje informativo y construyo una memoria colectiva viva."
    ),
    (
        "La cartografia nautica evoluciono desde los portulanos medievales del Mediterraneo, trazados empiricamente con "
        "redes de rumbos magneticos y distancias estimadas a estima, hasta las proyecciones matematicas rigurosas del "
        "Renacimiento. La proyeccion cilindrica conforme propuesta por Gerardus Mercator en el siglo dieciseis resolvio "
        "un problema practico decisivo para los pilotos oceanicos: representar cualquier trayectoria de rumbo constante "
        "o loxodromica como una simple linea recta sobre la carta plana. Aunque esta transformacion exagera enormemente "
        "el area aparente de las tierras cercanas a los polos, su preservacion local de angulos la mantuvo vigente durante "
        "siglos en la navegacion maritima y aerea."
    ),
    (
        "Los sistemas de andenes y terrazas agricolas construidos en las cordilleras andinas evidencian una ingenieria "
        "agronomica notable basada en el manejo fino de microclimas, drenaje interno y fertilidad del suelo. Cada terraza "
        "posee un muro de piedra ligeramente inclinado que retiene el empuje del terreno y absorbe radiacion solar durante "
        "el dia, liberando calor lento por la noche para proteger cultivos sensibles contra las heladas radiativas de "
        "altura. Debajo de la capa vegetal superficial, capas graduadas de grava y arena evacuan excesos de agua pluvial "
        "sin arrastrar nutrientes, permitiendo producir cosechas diversas en laderas que de otro modo sufririan erosion "
        "severa."
    ),
    (
        "En acustica arquitectonica de auditorios y salas sinfonicas, el tiempo de reverberacion optimo no es una constante "
        "universal sino un parametro que depende del volumen del recinto, la absorcion del publico y el caracter del "
        "repertorio musical. Las salas destinadas a musica de camara o palabra hablada requieren reverberaciones breves "
        "que privilegien la inteligibilidad silabica, mientras las obras orquestales romanticas ganan calidez y cohesion "
        "timbrica alrededor de dos segundos. Mediante reflectores suspendidos y paneles difusores geometricos en las "
        "paredes laterales, los ingenieros garantizan reflexiones tempranas envolventes y eliminan ecos flotantes o "
        "focalizaciones molestas en las localidades traseras."
    ),
    (
        "La gestion integral de residuos solidos urbanos en ciudades contemporaneas sigue una jerarquia clara que prioriza "
        "la prevencion en origen, el ecodiseno de envases reutilizables y la separacion selectiva de la fraccion organica "
        "destinada a compostaje industrial o digestion anaerobica con recuperacion de biogas. Cuando los programas "
        "municipales combinan recoleccion diferenciada puerta a puerta, estaciones de transferencia limpias y tarifas "
        "transparentes proporcionales al volumen no reciclable, las tasas de recuperacion material crecen sostenidamente. "
        "Reducir el entierro de materia organica en rellenos sanitarios disminuye ademas las emisiones fugitivas de metano "
        "y la generacion de lixiviados contaminantes."
    ),
    (
        "La geofisica aplicada a la exploracion de acuiferos profundos combina sondeos electricos verticales, tomografia "
        "de resistividad y perfiles sismicos de refraccion para cartografiar capas permeables sin perforar pozos de prueba "
        "costosos a ciegas. Dado que las arenas saturadas de agua dulce presentan firmas electricas distintas frente a "
        "arcillas impermeables o acuiferos salobres, la inversion conjunta de multiples sensores geofisicos reduce la "
        "incertidumbre geologica antes de definir la ubicacion definitiva de una captacion. Posteriormente, las pruebas "
        "de bombeo escalonado permiten estimar la transmisividad hidraulica y fijar caudales de extraccion sostenibles "
        "que eviten el abatimiento irreversible del nivel freatico."
    ),
    (
        "La restauracion de documentos antiguos sobre papel de trapo y pergamino exige diagnosticar primero la composicion "
        "quimica de las tintas ferrogálicas, los pigmentos minerales y los adhesivos empleados en encuadernaciones previas. "
        "Con el paso de los siglos, la oxidacion catalizada por iones de hierro en ambientes humedos acido-degrada las "
        "cadenas de celulosa hasta perforar literalmente los trazos manuscritos. Los laboratorios de conservacion aplican "
        "tratamientos acuosos o no acuosos de desacidificacion controlada, consolidan desgarros con papel japones de fibra "
        "larga y almidon de trigo purificado, y resguardan las piezas en depositos climatizados con iluminacion libre de "
        "radiacion ultravioleta."
    ),
    (
        "En agronomía de precision, las redes de sensores de humedad del suelo instaladas a distintas profundidades del "
        "perfil radicular permiten programar riegos por goteo exactamente cuando el cultivo se acerca al umbral de estres "
        "hidrico leve. Integrar esas lecturas locales con imagenes multiespectrales de satelites y estaciones "
        "agrometeorologicas que calculan la evapotranspiracion diaria evita tanto el desperdicio de agua como la "
        "lixiviacion de fertilizantes nitrogenados hacia las napas subterraneas. En cultivos frutales perennes, el riego "
        "deficitario controlado durante etapas fenologicas especificas logra incluso concentrar azucares y compuestos "
        "fenolicos sin mermar el calibre comercial de la cosecha."
    ),
    (
        "La historia de la astronomia mesoamericana revela una observacion sistematica y paciente de los ciclos sinodicos "
        "de Venus, los solsticios y los periodos de eclipses solares y lunares durante mas de un milenio. Sin instrumentos "
        "opticos de aumento, los especialistas empleaban alineamientos arquitectonicos monumentales, varillas cruzadas de "
        "mira y horizontes montanosos notables como referencias fijas para registrar desplazamientos angulares con notable "
        "precision. Estos registros periodicos quedaron plasmados en tablas jeroglificas y codices que articulaban el "
        "calendario ritual de doscientos sesenta dias con el ano solar agricola de trescientos sesenta y cinco dias."
    ),

    # =========================================================================
    # Domain 3: Code — Python, Rust, C, C++, Go, TypeScript, SQL (16 passages)
    # =========================================================================
    (
        "import heapq\n"
        "from typing import Dict, List, Tuple\n\n"
        "def dijkstra_with_paths(graph: Dict[int, List[Tuple[int, float]]], source: int) -> Tuple[Dict[int, float], Dict[int, int]]:\n"
        "    \"\"\"Compute shortest distances and predecessor pointers on a non-negative weighted directed graph.\"\"\"\n"
        "    dist: Dict[int, float] = {source: 0.0}\n"
        "    parent: Dict[int, int] = {}\n"
        "    heap: List[Tuple[float, int]] = [(0.0, source)]\n"
        "    while heap:\n"
        "        cur_dist, u = heapq.heappop(heap)\n"
        "        if cur_dist > dist.get(u, float('inf')):\n"
        "            continue\n"
        "        for v, weight in graph.get(u, []):\n"
        "            if weight < 0.0:\n"
        "                raise ValueError(f'Negative edge weight {weight} not allowed')\n"
        "            cand = cur_dist + weight\n"
        "            if cand < dist.get(v, float('inf')):\n"
        "                dist[v] = cand\n"
        "                parent[v] = u\n"
        "                heapq.heappush(heap, (cand, v))\n"
        "    return dist, parent\n"
    ),
    (
        "from collections import OrderedDict\n"
        "from typing import Generic, Optional, TypeVar\n\n"
        "K = TypeVar('K')\n"
        "V = TypeVar('V')\n\n"
        "class BoundedLRUCache(Generic[K, V]):\n"
        "    \"\"\"O(1) least-recently-used cache tracking hit/miss statistics and eviction callbacks.\"\"\"\n"
        "    def __init__(self, capacity: int) -> None:\n"
        "        if capacity <= 0:\n"
        "            raise ValueError('capacity must be positive')\n"
        "        self._cap = capacity\n"
        "        self._items: OrderedDict[K, V] = OrderedDict()\n"
        "        self.hits = 0\n"
        "        self.misses = 0\n\n"
        "    def get(self, key: K) -> Optional[V]:\n"
        "        val = self._items.get(key)\n"
        "        if val is None:\n"
        "            self.misses += 1\n"
        "            return None\n"
        "        self.hits += 1\n"
        "        self._items.move_to_end(key)\n"
        "        return val\n\n"
        "    def put(self, key: K, value: V) -> Optional[tuple[K, V]]:\n"
        "        self._items[key] = value\n"
        "        self._items.move_to_end(key)\n"
        "        if len(self._items) > self._cap:\n"
        "            return self._items.popitem(last=False)\n"
        "        return None\n"
    ),
    (
        "pub struct DisjointSet {\n"
        "    parent: Vec<usize>,\n"
        "    rank: Vec<u8>,\n"
        "    components: usize,\n"
        "}\n\n"
        "impl DisjointSet {\n"
        "    pub fn new(n: usize) -> Self {\n"
        "        Self { parent: (0..n).collect(), rank: vec![0; n], components: n }\n"
        "    }\n\n"
        "    pub fn find(&mut self, mut x: usize) -> usize {\n"
        "        while self.parent[x] != x {\n"
        "            let gp = self.parent[self.parent[x]];\n"
        "            self.parent[x] = gp;\n"
        "            x = gp;\n"
        "        }\n"
        "        x\n"
        "    }\n\n"
        "    pub fn union(&mut self, a: usize, b: usize) -> bool {\n"
        "        let (mut ra, mut rb) = (self.find(a), self.find(b));\n"
        "        if ra == rb { return false; }\n"
        "        if self.rank[ra] < self.rank[rb] { std::mem::swap(&mut ra, &mut rb); }\n"
        "        self.parent[rb] = ra;\n"
        "        if self.rank[ra] == self.rank[rb] { self.rank[ra] += 1; }\n"
        "        self.components -= 1;\n"
        "        true\n"
        "    }\n"
        "}\n"
    ),
    (
        "#include <stddef.h>\n"
        "#include <stdint.h>\n\n"
        "static uint32_t crc32_table[256];\n"
        "static int crc32_ready = 0;\n\n"
        "void crc32_init_table(void) {\n"
        "    for (uint32_t i = 0; i < 256; ++i) {\n"
        "        uint32_t c = i;\n"
        "        for (int bit = 0; bit < 8; ++bit) {\n"
        "            c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);\n"
        "        }\n"
        "        crc32_table[i] = c;\n"
        "    }\n"
        "    crc32_ready = 1;\n"
        "}\n\n"
        "uint32_t crc32_update(uint32_t state, const uint8_t *buf, size_t len) {\n"
        "    if (!crc32_ready) crc32_init_table();\n"
        "    uint32_t crc = ~state;\n"
        "    for (size_t i = 0; i < len; ++i) {\n"
        "        crc = crc32_table[(crc ^ buf[i]) & 0xFFu] ^ (crc >> 8);\n"
        "    }\n"
        "    return ~crc;\n"
        "}\n"
    ),
    (
        "WITH monthly_cohort AS (\n"
        "    SELECT region_code,\n"
        "           DATE_TRUNC('month', order_timestamp) AS order_month,\n"
        "           SUM(unit_price_cents * quantity) / 100.0 AS gross_revenue,\n"
        "           COUNT(DISTINCT account_id) AS active_accounts,\n"
        "           COUNT(*) AS line_items\n"
        "    FROM analytics.fulfillment_lines\n"
        "    WHERE fulfillment_status = 'delivered'\n"
        "      AND order_timestamp >= TIMESTAMP '2025-01-01 00:00:00'\n"
        "    GROUP BY 1, 2\n"
        "),\n"
        "ranked_regions AS (\n"
        "    SELECT region_code, order_month, gross_revenue, active_accounts,\n"
        "           AVG(gross_revenue) OVER (\n"
        "               PARTITION BY region_code ORDER BY order_month\n"
        "               ROWS BETWEEN 2 PRECEDING AND CURRENT ROW\n"
        "           ) AS rolling_3m_revenue,\n"
        "           LAG(gross_revenue) OVER (PARTITION BY region_code ORDER BY order_month) AS prev_month_revenue\n"
        "    FROM monthly_cohort\n"
        ")\n"
        "SELECT *, ROUND((gross_revenue - prev_month_revenue) / NULLIF(prev_month_revenue, 0) * 100.0, 2) AS mom_pct\n"
        "FROM ranked_regions\n"
        "ORDER BY region_code, order_month;\n"
    ),
    (
        "export interface RetryPolicy {\n"
        "  maxAttempts: number;\n"
        "  baseDelayMs: number;\n"
        "  maxDelayMs: number;\n"
        "}\n\n"
        "export async function fetchJsonWithBackoff<T>(\n"
        "  url: string,\n"
        "  init: RequestInit = {},\n"
        "  policy: RetryPolicy = { maxAttempts: 4, baseDelayMs: 120, maxDelayMs: 2500 }\n"
        "): Promise<T> {\n"
        "  let lastError: unknown;\n"
        "  for (let attempt = 1; attempt <= policy.maxAttempts; attempt++) {\n"
        "    try {\n"
        "      const resp = await fetch(url, init);\n"
        "      if (resp.ok) return (await resp.json()) as T;\n"
        "      if (resp.status >= 400 && resp.status < 500 && resp.status !== 429) {\n"
        "        throw new Error(`Non-retryable HTTP ${resp.status} for ${url}`);\n"
        "      }\n"
        "      lastError = new Error(`Transient HTTP ${resp.status}`);\n"
        "    } catch (err) {\n"
        "      lastError = err;\n"
        "      if (attempt === policy.maxAttempts) break;\n"
        "    }\n"
        "    const jitter = Math.random() * 0.25 + 0.875;\n"
        "    const waitMs = Math.min(policy.maxDelayMs, policy.baseDelayMs * (2 ** (attempt - 1))) * jitter;\n"
        "    await new Promise((resolve) => setTimeout(resolve, waitMs));\n"
        "  }\n"
        "  throw lastError;\n"
        "}\n"
    ),
    (
        "from collections import deque\n"
        "from typing import List, Tuple\n\n"
        "def kahn_topological_layers(num_nodes: int, edges: List[Tuple[int, int]]) -> List[List[int]]:\n"
        "    \"\"\"Group DAG nodes into parallel execution waves; raises ValueError if a cycle exists.\"\"\"\n"
        "    adj: List[List[int]] = [[] for _ in range(num_nodes)]\n"
        "    indeg = [0] * num_nodes\n"
        "    for src, dst in edges:\n"
        "        adj[src].append(dst)\n"
        "        indeg[dst] += 1\n"
        "    frontier = deque(node for node in range(num_nodes) if indeg[node] == 0)\n"
        "    layers: List[List[int]] = []\n"
        "    visited = 0\n"
        "    while frontier:\n"
        "        wave = [frontier.popleft() for _ in range(len(frontier))]\n"
        "        layers.append(wave)\n"
        "        visited += len(wave)\n"
        "        for u in wave:\n"
        "            for v in adj[u]:\n"
        "                indeg[v] -= 1\n"
        "                if indeg[v] == 0:\n"
        "                    frontier.append(v)\n"
        "    if visited != num_nodes:\n"
        "        raise ValueError('Input dependency graph contains at least one cycle')\n"
        "    return layers\n"
    ),
    (
        "package limiter\n\n"
        "import (\n"
        "    \"math\"\n"
        "    \"sync\"\n"
        "    \"time\"\n"
        ")\n\n"
        "type TokenBucket struct {\n"
        "    mu         sync.Mutex\n"
        "    capacity   float64\n"
        "    tokens     float64\n"
        "    refillRate float64\n"
        "    lastRefill time.Time\n"
        "}\n\n"
        "func NewTokenBucket(capacity, refillRate float64, now time.Time) *TokenBucket {\n"
        "    return &TokenBucket{capacity: capacity, tokens: capacity, refillRate: refillRate, lastRefill: now}\n"
        "}\n\n"
        "func (tb *TokenBucket) Allow(now time.Time, cost float64) bool {\n"
        "    tb.mu.Lock()\n"
        "    defer tb.mu.Unlock()\n"
        "    if elapsed := now.Sub(tb.lastRefill).Seconds(); elapsed > 0 {\n"
        "        tb.tokens = math.Min(tb.capacity, tb.tokens+elapsed*tb.refillRate)\n"
        "        tb.lastRefill = now\n"
        "    }\n"
        "    if tb.tokens < cost {\n"
        "        return false\n"
        "    }\n"
        "    tb.tokens -= cost\n"
        "    return true\n"
        "}\n"
    ),
    (
        "def parse_rfc4180_record(line: str) -> list[str]:\n"
        "    \"\"\"Parse a single CSV row handling escaped double-quotes and embedded commas.\"\"\"\n"
        "    fields: list[str] = []\n"
        "    buf: list[str] = []\n"
        "    in_quotes = False\n"
        "    i = 0\n"
        "    n = len(line)\n"
        "    while i < n:\n"
        "        ch = line[i]\n"
        "        if in_quotes:\n"
        "            if ch == '\"':\n"
        "                if i + 1 < n and line[i + 1] == '\"':\n"
        "                    buf.append('\"')\n"
        "                    i += 1\n"
        "                else:\n"
        "                    in_quotes = False\n"
        "            else:\n"
        "                buf.append(ch)\n"
        "        elif ch == '\"' and not buf:\n"
        "            in_quotes = True\n"
        "        elif ch == ',':\n"
        "            fields.append(''.join(buf))\n"
        "            buf.clear()\n"
        "        else:\n"
        "            buf.append(ch)\n"
        "        i += 1\n"
        "    if in_quotes:\n"
        "        raise ValueError('Unterminated quoted field in CSV record')\n"
        "    fields.append(''.join(buf))\n"
        "    return fields\n"
    ),
    (
        "#include <algorithm>\n"
        "#include <cmath>\n"
        "#include <vector>\n\n"
        "struct Vec2 {\n"
        "    double x;\n"
        "    double y;\n"
        "};\n\n"
        "static double cross_2d(const Vec2& o, const Vec2& a, const Vec2& b) {\n"
        "    return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);\n"
        "}\n\n"
        "std::vector<Vec2> convex_hull_monotone(std::vector<Vec2> pts) {\n"
        "    std::sort(pts.begin(), pts.end(), [](const Vec2& a, const Vec2& b) {\n"
        "        return a.x < b.x || (a.x == b.x && a.y < b.y);\n"
        "    });\n"
        "    std::vector<Vec2> hull;\n"
        "    for (const auto& p : pts) {\n"
        "        while (hull.size() >= 2 && cross_2d(hull[hull.size() - 2], hull.back(), p) <= 0.0)\n"
        "            hull.pop_back();\n"
        "        hull.push_back(p);\n"
        "    }\n"
        "    const size_t lower_sz = hull.size() + 1;\n"
        "    for (auto it = pts.rbegin() + 1; it != pts.rend(); ++it) {\n"
        "        while (hull.size() >= lower_sz && cross_2d(hull[hull.size() - 2], hull.back(), *it) <= 0.0)\n"
        "            hull.pop_back();\n"
        "        hull.push_back(*it);\n"
        "    }\n"
        "    if (hull.size() > 1) hull.pop_back();\n"
        "    return hull;\n"
        "}\n"
    ),
    (
        "def levenshtein_with_ops(src: str, dst: str) -> tuple[int, list[str]]:\n"
        "    \"\"\"Return minimum edit distance and aligned edit operations between two strings.\"\"\"\n"
        "    m, n = len(src), len(dst)\n"
        "    dp = [[0] * (n + 1) for _ in range(m + 1)]\n"
        "    for i in range(m + 1):\n"
        "        dp[i][0] = i\n"
        "    for j in range(n + 1):\n"
        "        dp[0][j] = j\n"
        "    for i in range(1, m + 1):\n"
        "        for j in range(1, n + 1):\n"
        "            sub = dp[i - 1][j - 1] + (0 if src[i - 1] == dst[j - 1] else 1)\n"
        "            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, sub)\n"
        "    ops: list[str] = []\n"
        "    i, j = m, n\n"
        "    while i > 0 or j > 0:\n"
        "        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + (src[i - 1] != dst[j - 1]):\n"
        "            ops.append('eq' if src[i - 1] == dst[j - 1] else f'sub:{src[i-1]}->{dst[j-1]}')\n"
        "            i -= 1; j -= 1\n"
        "        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:\n"
        "            ops.append(f'del:{src[i-1]}'); i -= 1\n"
        "        else:\n"
        "            ops.append(f'ins:{dst[j-1]}'); j -= 1\n"
        "    ops.reverse()\n"
        "    return dp[m][n], ops\n"
    ),
    (
        "pub fn merge_and_measure_spans(mut intervals: Vec<(i64, i64)>) -> (Vec<(i64, i64)>, i64) {\n"
        "    if intervals.is_empty() {\n"
        "        return (Vec::new(), 0);\n"
        "    }\n"
        "    intervals.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));\n"
        "    let mut merged = Vec::with_capacity(intervals.len());\n"
        "    let mut cur = intervals[0];\n"
        "    let mut covered: i64 = 0;\n"
        "    for &(start, end) in &intervals[1..] {\n"
        "        if start <= cur.1 {\n"
        "            if end > cur.1 { cur.1 = end; }\n"
        "        } else {\n"
        "            covered += (cur.1 - cur.0).max(0);\n"
        "            merged.push(cur);\n"
        "            cur = (start, end);\n"
        "        }\n"
        "    }\n"
        "    covered += (cur.1 - cur.0).max(0);\n"
        "    merged.push(cur);\n"
        "    (merged, covered)\n"
        "}\n"
    ),
    (
        "def reservoir_sample(stream, k: int, seed: int = 17) -> list:\n"
        "    \"\"\"Algorithm R with optimal skip jumps (Algorithm L) for uniform streaming sampling.\"\"\"\n"
        "    import math, random\n"
        "    rng = random.Random(seed)\n"
        "    it = iter(stream)\n"
        "    sample = []\n"
        "    for _ in range(k):\n"
        "        try:\n"
        "            sample.append(next(it))\n"
        "        except StopIteration:\n"
        "            return sample\n"
        "    w = math.exp(math.log(rng.random()) / k)\n"
        "    idx = k\n"
        "    while True:\n"
        "        skip = int(math.floor(math.log(rng.random()) / math.log(1.0 - w))) + 1\n"
        "        for _ in range(skip - 1):\n"
        "            if next(it, None) is None:\n"
        "                return sample\n"
        "        item = next(it, None)\n"
        "        if item is None:\n"
        "            return sample\n"
        "        sample[rng.randrange(k)] = item\n"
        "        w *= math.exp(math.log(rng.random()) / k)\n"
        "        idx += skip\n"
    ),
    (
        "class TrieNode:\n"
        "    __slots__ = ('children', 'terminal', 'freq')\n"
        "    def __init__(self) -> None:\n"
        "        self.children: dict[str, TrieNode] = {}\n"
        "        self.terminal = False\n"
        "        self.freq = 0\n\n"
        "class PrefixDictionary:\n"
        "    def __init__(self) -> None:\n"
        "        self.root = TrieNode()\n\n"
        "    def insert(self, word: str, weight: int = 1) -> None:\n"
        "        cur = self.root\n"
        "        for ch in word:\n"
        "            nxt = cur.children.get(ch)\n"
        "            if nxt is None:\n"
        "                nxt = TrieNode()\n"
        "                cur.children[ch] = nxt\n"
        "            cur = nxt\n"
        "        cur.terminal = True\n"
        "        cur.freq += weight\n\n"
        "    def top_completions(self, prefix: str, limit: int = 5) -> list[tuple[str, int]]:\n"
        "        cur = self.root\n"
        "        for ch in prefix:\n"
        "            cur = cur.children.get(ch)\n"
        "            if cur is None:\n"
        "                return []\n"
        "        hits: list[tuple[str, int]] = []\n"
        "        stack = [(cur, list(prefix))]\n"
        "        while stack:\n"
        "            node, chars = stack.pop()\n"
        "            if node.terminal:\n"
        "                hits.append((''.join(chars), node.freq))\n"
        "            for ch, child in node.children.items():\n"
        "                stack.append((child, chars + [ch]))\n"
        "        hits.sort(key=lambda pair: (-pair[1], pair[0]))\n"
        "        return hits[:limit]\n"
    ),
    (
        "def solve_tridiagonal(lower: list[float], diag: list[float], upper: list[float], rhs: list[float]) -> list[float]:\n"
        "    \"\"\"Thomas algorithm for strictly diagonally dominant tridiagonal linear systems in O(n).\"\"\"\n"
        "    n = len(diag)\n"
        "    if n == 0:\n"
        "        return []\n"
        "    c_prime = [0.0] * n\n"
        "    d_prime = [0.0] * n\n"
        "    c_prime[0] = upper[0] / diag[0] if n > 1 else 0.0\n"
        "    d_prime[0] = rhs[0] / diag[0]\n"
        "    for i in range(1, n):\n"
        "        denom = diag[i] - lower[i - 1] * c_prime[i - 1]\n"
        "        if abs(denom) < 1e-15:\n"
        "            raise ZeroDivisionError(f'Singular pivot at row {i}')\n"
        "        if i < n - 1:\n"
        "            c_prime[i] = upper[i] / denom\n"
        "        d_prime[i] = (rhs[i] - lower[i - 1] * d_prime[i - 1]) / denom\n"
        "    x = [0.0] * n\n"
        "    x[-1] = d_prime[-1]\n"
        "    for i in range(n - 2, -1, -1):\n"
        "        x[i] = d_prime[i] - c_prime[i] * x[i + 1]\n"
        "    return x\n"
    ),
    (
        "def shunting_yard_eval(tokens: list[str]) -> float:\n"
        "    \"\"\"Evaluate an infix arithmetic expression with +, -, *, /, and parentheses.\"\"\"\n"
        "    prec = {'+': 1, '-': 1, '*': 2, '/': 2}\n"
        "    output: list[str] = []\n"
        "    ops: list[str] = []\n"
        "    for tok in tokens:\n"
        "        if tok in prec:\n"
        "            while ops and ops[-1] in prec and prec[ops[-1]] >= prec[tok]:\n"
        "                output.append(ops.pop())\n"
        "            ops.append(tok)\n"
        "        elif tok == '(':\n"
        "            ops.append(tok)\n"
        "        elif tok == ')':\n"
        "            while ops and ops[-1] != '(':\n"
        "                output.append(ops.pop())\n"
        "            ops.pop()\n"
        "        else:\n"
        "            output.append(tok)\n"
        "    while ops:\n"
        "        output.append(ops.pop())\n"
        "    vals: list[float] = []\n"
        "    for tok in output:\n"
        "        if tok in prec:\n"
        "            b, a = vals.pop(), vals.pop()\n"
        "            vals.append(a + b if tok == '+' else a - b if tok == '-' else a * b if tok == '*' else a / b)\n"
        "        else:\n"
        "            vals.append(float(tok))\n"
        "    return vals[0]\n"
    ),

    # =========================================================================
    # Domain 4: Mathematics, Probability, Statistics, Optimization (16 passages)
    # =========================================================================
    (
        "Let A be a symmetric positive definite real matrix of dimension n by n. By the finite-dimensional spectral "
        "theorem, A admits an orthogonal eigendecomposition Q Lambda Q^T where every diagonal entry of Lambda is strictly "
        "positive. Consequently, the quadratic form x^T A x defines a valid inner product on R^n, every leading principal "
        "minor has strictly positive determinant, and A factors uniquely as L L^T where L is lower triangular with "
        "positive diagonal elements. In numerical linear algebra, Cholesky factorization requires half the floating-point "
        "operations of general LU decomposition and needs no row pivoting because symmetry and positive definiteness "
        "bound element growth unconditionally."
    ),
    (
        "Bayes theorem provides a coherent calculus for updating prior beliefs over latent parameters whenever new "
        "observational data are gathered under an explicit likelihood model. Because the denominator integrates the "
        "product of likelihood and prior across the entire parameter space, exact analytical inference is straightforward "
        "primarily when the prior belongs to a conjugate exponential family such as Beta-Binomial, Dirichlet-Multinomial, "
        "or Normal-Inverse-Wishart models. For non-conjugate hierarchical models with hundreds of coupled latent "
        "variables, practitioners rely on Hamiltonian Monte Carlo or stochastic variational inference to approximate "
        "posterior expectations and credible intervals reliably."
    ),
    (
        "The central limit theorem establishes that properly centered and rescaled sums of independent identically "
        "distributed random variables with finite mean and positive finite variance converge in distribution to a "
        "standard Gaussian law regardless of the underlying discrete or continuous density. Quantitative refinements such "
        "as the Berry-Esseen inequality bound the worst-case cumulative distribution error inversely with the square root "
        "of sample size multiplied by the third absolute standardized moment. When observations instead originate from "
        "heavy-tailed Pareto or Cauchy distributions lacking finite variance, normalized sums converge not to a Gaussian "
        "but to skewed or symmetric alpha-stable limit laws dominated by rare extreme draws."
    ),
    (
        "Fourier analysis represents square-integrable periodic functions as orthogonal linear combinations of complex "
        "harmonic exponentials whose coefficients capture signal amplitude and phase at discrete integer frequencies. "
        "Parseval identity guarantees that total signal energy integrated over a period in the time domain equals the "
        "sum of squared coefficient magnitudes in the frequency domain, establishing an isometric isomorphism between "
        "L^2 spaces. In discrete signal processing, the Cooley-Tukey fast Fourier transform exploits recursive butterfly "
        "factorizations of roots of unity to reduce polynomial multiplication and linear convolution from quadratic time "
        "to O(N log N) arithmetic operations."
    ),
    (
        "Convex optimization occupies a central role in applied mathematics because every local minimizer of a convex "
        "objective over a convex feasible set is automatically a global minimizer. Under mild regularity assumptions "
        "such as Slater interior-point condition, strong Lagrangian duality holds and the Karush-Kuhn-Tucker conditions "
        "provide both necessary and sufficient certificates of global optimality. Primal-dual interior-point methods "
        "augment inequality constraints with logarithmic barrier terms and follow the smooth central path using damped "
        "Newton steps, achieving ten digits of accuracy in a few dozen iterations even on large sparse conic programs."
    ),
    (
        "In information theory, Shannon entropy quantifies the irreducible lower bound on the average number of bits per "
        "symbol needed to losslessly encode realizations from a discrete memoryless source. Huffman coding approaches "
        "this bound within one bit per symbol using prefix-free binary trees, while arithmetic coding and asymmetric "
        "numeral systems achieve arbitrarily tight compression ratios by allocating fractional bit lengths directly "
        "matched to adaptive symbol probabilities. Relative entropy, also known as Kullback-Leibler divergence, measures "
        "the exact extra bit penalty incurred when messages generated by a true distribution P are compressed using a "
        "code optimized for a mismatched model Q."
    ),
    (
        "Gaussian quadrature rules achieve extraordinary algebraic accuracy when integrating smooth functions over bounded "
        "intervals by optimizing both evaluation abscissas and quadrature weights simultaneously rather than spacing nodes "
        "uniformly. Placing n nodes at the roots of the n-th degree Legendre orthogonal polynomial integrates every "
        "polynomial up to degree 2n - 1 exactly, avoiding the wild boundary oscillations that ruin high-order Newton-Cotes "
        "formulas. In adaptive integration libraries, Gauss-Kronrod pairs nest n + 1 extra nodes inside an existing "
        "n-point rule so an embedded error estimator reuses all prior function evaluations while subdividing regions near "
        "integrable endpoint singularities."
    ),
    (
        "Singular value decomposition generalizes eigendecomposition to arbitrary rectangular matrices by writing any "
        "m-by-n matrix M as U Sigma V^T, where U and V have orthonormal columns and Sigma holds non-negative singular "
        "values sorted in descending order. The Eckart-Young-Mirsky theorem proves that truncating the expansion to its "
        "top k singular triplets produces the optimal rank-k approximation under both the Frobenius norm and the spectral "
        "operator norm. When matrices are too large to factor directly, randomized range finders multiply M by a handful "
        "of Gaussian test vectors and perform subspace iteration to capture the dominant singular subspace in just two "
        "streaming passes."
    ),
    (
        "Ordinary differential equations governing damped linear oscillators divide cleanly into three qualitative regimes "
        "according to the discriminant of their quadratic characteristic polynomial. Underdamped systems possess complex "
        "conjugate roots and oscillate inside exponentially decaying envelopes, overdamped systems have two distinct real "
        "negative roots and creep back toward equilibrium sluggishly, and critically damped systems have a repeated real "
        "root that settles as rapidly as possible without overshoot. When stiff chemical or electrical networks combine "
        "microsecond transients with multi-second dynamics, explicit Runge-Kutta integrators face severe step-size "
        "stability limits and implicit backward differentiation formulas become indispensable."
    ),
    (
        "In combinatorics and graph theory, Hall marriage theorem characterizes exactly when a bipartite graph admits a "
        "matching covering every vertex on the left side: every subset S of left vertices must collectively touch at "
        "least |S| distinct neighbors on the right. This classic existential criterion generalizes directly to maximum "
        "flow and minimum cut duality in capacitated networks via the Ford-Fulkerson theorem. Efficient polynomial-time "
        "algorithms such as Dinic blocking flows and push-relabel preflows solve large assignment, bipartite matching, "
        "and image-segmentation cut instances with millions of edges in fractions of a second."
    ),
    (
        "High-dimensional geometry exhibits striking counterintuitive concentration phenomena rarely visible in two or "
        "three dimensions. Almost all volume of a unit hypersphere concentrates inside a thin equatorial shell near its "
        "boundary, and any two independently drawn isotropic random vectors are nearly orthogonal with overwhelming "
        "probability. The Johnson-Lindenstrauss lemma leverages this concentration of measure to prove that any set of "
        "N points in arbitrary Euclidean dimension can be projected linearly into O(eps^-2 log N) dimensions using "
        "random Gaussian or sparse Rademacher matrices while preserving all pairwise Euclidean distances within a "
        "multiplicative factor of one plus or minus epsilon."
    ),
    (
        "Bootstrap resampling estimates the sampling variability and bias of complex statistical estimators without "
        "requiring closed-form asymptotic variance formulas. By repeatedly drawing samples of size n with replacement "
        "from the empirical distribution of observed data and recomputing the statistic on each replicate, analysts obtain "
        "non-parametric confidence intervals for medians, trimmed means, and nonlinear regression ratios. Care is required "
        "when observations exhibit temporal autocorrelation or hierarchical clustering: naive independent resampling "
        "underestimates true uncertainty unless replaced by moving-block or cluster-level bootstrap schemes that preserve "
        "the underlying dependence structure."
    ),
    (
        "In partial differential equations, elliptic, parabolic, and hyperbolic operators exhibit fundamentally different "
        "regularity and domain-of-dependence behaviors. Solutions to Laplace and Poisson equations smooth boundary data "
        "instantaneously everywhere in the interior, the heat equation diffuses sharp initial temperature spikes over "
        "positive time with infinite propagation speed, and the wave equation transports disturbances along characteristic "
        "cones at finite speed without destroying discontinuities. Finite-element discretizations recast these boundary "
        "value problems in weak variational form over triangulated meshes, enabling adaptive local refinement around "
        "re-entrant corners and steep boundary layers."
    ),
    (
        "Elementary number theory underpins public-key cryptography through the stark computational asymmetry between "
        "modular exponentiation and integer factorization or discrete logarithms. Computing a^e mod n takes only O(log e) "
        "modular multiplications via binary square-and-multiply, whereas recovering the secret exponent or prime factors "
        "of a two-thousand-bit semiprime remains infeasible on classical hardware under the best known number field "
        "sieve. Elliptic curve groups over finite prime fields achieve equivalent security margins with far shorter "
        "two-hundred-fifty-six-bit keys because generic square-root attacks like Pollard rho lack an index-calculus "
        "subexponential shortcut on well-chosen curves."
    ),
    (
        "Dynamic programming solves sequential decision problems exhibiting optimal substructure and overlapping "
        "subproblems by caching value functions rather than recomputing identical recursive branches exponentially many "
        "times. In infinite-horizon discounted Markov decision processes, Bellman optimality defines a contraction "
        "mapping in the infinity norm whose unique fixed point yields the optimal stationary policy. Value iteration "
        "applies the Bellman operator iteratively until residuals vanish, whereas policy iteration alternates exact "
        "linear policy evaluation with greedy improvement steps and typically converges to the exact optimal policy in "
        "surprisingly few outer iterations."
    ),
    (
        "Ridge regression and LASSO regularization address multicollinearity and overfitting in high-dimensional linear "
        "models where the number of candidate predictors approaches or exceeds the number of observations. Adding an "
        "L2 squared-norm penalty shrinks correlated coefficients smoothly toward zero and improves the condition number "
        "of the Gram matrix X^T X + lambda I, yielding a closed-form solution that reduces prediction variance at the "
        "expense of modest bias. Replacing the squared norm with an L1 penalty introduces corners along coordinate axes "
        "that drive irrelevant weights identically to zero, performing automatic feature selection alongside estimation."
    ),
]


CORPUS_PART_2: list[str] = [
    # =========================================================================
    # Domain 5: Physics, Chemistry, Biology, Earth Sciences, Astronomy (16, EN)
    # =========================================================================
    (
        "In statistical thermodynamics, the Helmholtz free energy F = U - T S governs spontaneous evolution of closed "
        "systems maintained at constant temperature and constant volume. Equilibrium states minimize F by striking a "
        "temperature-dependent balance between lowering internal potential energy U and maximizing configurational "
        "entropy S across accessible microstates. Near second-order phase transitions such as the ferromagnetic Curie "
        "point, correlation lengths diverge as universal power laws governed solely by spatial dimensionality and order-"
        "parameter symmetry rather than microscopic lattice constants, a universality explained rigorously by the "
        "renormalization group flow of effective coarse-grained Hamiltonians."
    ),
    (
        "Enzyme catalysis accelerates biochemical reactions by many orders of magnitude without altering the overall "
        "thermodynamic Gibbs free energy difference between substrates and final products. Active-site residues stabilize "
        "the high-energy transition state through precise hydrogen-bond networks, electrostatic complementarity, and acid-"
        "base proton shuttles, dramatically lowering the activation enthalpy barrier. Under steady-state Michaelis-Menten "
        "kinetics, initial reaction velocity rises linearly at low substrate levels and saturates asymptotically toward "
        "V_max once active sites become fully occupied, while allosteric effectors modulate affinity remotely by shifting "
        "conformational equilibria between tense and relaxed quaternary states."
    ),
    (
        "Plate tectonics unifies continental drift, seafloor spreading, oceanic trench subduction, and intraplate seismic "
        "belts within a single mechanical framework driven by mantle convection and slab-pull forces. Along mid-ocean "
        "ridges, decompression melting of upwelling peridotite continuously generates fresh basaltic oceanic crust that "
        "records geomagnetic polarity reversals in symmetric magnetic stripes on the seafloor. As aging lithosphere cools "
        "and grows denser than the underlying asthenosphere, it sinks along convergent margins, releasing bound water "
        "that lowers the melting point of the overlying mantle wedge and fuels explosive calc-alkaline arc volcanism."
    ),
    (
        "Oxygenic photosynthesis captures solar photons inside pigment-protein antennae embedded in chloroplast thylakoid "
        "membranes to split liquid water into molecular oxygen, protons, and high-energy electrons. Photosystems II and I "
        "operate in series along the Z-scheme electron transport chain, pumping protons into the thylakoid lumen while "
        "reducing NADP+ to NADPH on the stromal face. The resulting transmembrane electrochemical proton gradient drives "
        "rotary ATP synthase turbines that phosphorylate ADP, supplying both chemical energy and reducing equivalents "
        "needed by RuBisCO and downstream Calvin-Benson enzymes to fix atmospheric carbon dioxide into triose phosphates."
    ),
    (
        "Kepler empirical laws of planetary motion revealed that bound orbits follow ellipses with the host star at one "
        "focus, sweep equal areas in equal intervals of time, and link squared orbital periods to cubed semi-major axes. "
        "Isaac Newton later derived all three laws from inverse-square universal gravitation and conservation of angular "
        "momentum, demonstrating that the proportionality constant depends on the combined mass of both orbiting bodies. "
        "Modern exoplanet transit photometry and radial-velocity spectrographs combine Keplerian dynamics with subtle "
        "transit-timing variations to measure both masses and bulk densities of worlds orbiting distant main-sequence stars."
    ),
    (
        "Electrochemical corrosion of structural metals in marine environments proceeds through coupled anodic oxidation "
        "and cathodic oxygen-reduction half-reactions bridged by conductive saltwater electrolytes. When two dissimilar "
        "alloys make direct electrical contact beneath the waterline, galvanic coupling accelerates dissolution of the "
        "more active metal unless prevented by insulating gaskets or sacrificial zinc and aluminum anodes. Industrial "
        "pipeline engineers further suppress corrosion using impressed-current cathodic protection rectifiers that hold "
        "steel surfaces at a slightly negative electrical potential relative to reference copper-sulfate electrodes "
        "buried in the surrounding moist soil."
    ),
    (
        "Eukaryotic cells regulate gene expression across multiple layered checkpoints extending far beyond simple "
        "promoter binding by RNA polymerase II. Chromatin remodeling complexes slide or evict nucleosomes to expose "
        "enhancer DNA motifs, while histone acetyltransferases neutralize lysine charges and loosen tightly compacted "
        "heterochromatin fibers. Once pre-messenger RNA is transcribed, the spliceosome excises non-coding introns and "
        "can assemble alternative exon combinations yielding distinct protein isoforms from a single genomic locus. "
        "Finally, microRNAs and ubiquitin-proteasome tags tune transcript stability and protein half-life rapidly in "
        "response to hormonal or metabolic stress signals."
    ),
    (
        "Atmospheric circulation on a rapidly rotating planet redistributes excess tropical solar heating toward polar "
        "latitudes through three meridional overturning cells in each hemisphere: Hadley, Ferrel, and Polar cells. "
        "Coriolis deflection turns equatorward surface return winds into persistent northeast and southeast trade winds, "
        "while poleward upper-tropospheric angular-momentum transport feeds narrow subtropical jet streams exceeding "
        "fifty meters per second. Baroclinic instability along sharp mid-latitude temperature gradients continuously "
        "spawns traveling Rossby waves and extratropical cyclones that mix warm subtropical air masses with cold polar "
        "outbreaks across continents."
    ),
    (
        "Superconductivity emerges in certain metals and layered cuprates below a material-specific critical temperature "
        "when electrical resistance drops identically to zero and internal magnetic flux is expelled via the Meissner "
        "effect. In conventional low-temperature superconductors explained by Bardeen-Cooper-Schrieffer theory, lattice "
        "phonon vibrations mediate a weak attractive interaction that binds electrons of opposite momentum and spin into "
        "bosonic Cooper pairs condensed into a single macroscopic quantum wavefunction. Because scattering an individual "
        "electron requires breaking a pair across a finite energy gap, persistent supercurrents circulate indefinitely "
        "around closed superconducting magnet coils used in medical MRI scanners and particle accelerators."
    ),
    (
        "Oceanic thermohaline circulation acts as a planetary conveyor belt driven by density contrasts produced through "
        "surface cooling, evaporation, sea-ice brine rejection, and freshwater runoff. In the subpolar North Atlantic "
        "and coastal Antarctic polynyas, cold salty surface waters become dense enough to sink several kilometers into "
        "abyssal basins, carrying dissolved oxygen and anthropogenic carbon dioxide into the deep ocean interior. "
        "Slow turbulent diapycnal mixing over rough submarine topography and wind-driven Southern Ocean upwelling return "
        "nutrient-rich deep waters to sunlit surface layers on timescales spanning centuries to a full millennium."
    ),
    (
        "Nuclear magnetic resonance spectroscopy exploits the quantized spin precession of nuclei with nonzero magnetic "
        "moments such as proton, carbon-13, and phosphorus-31 when placed inside a uniform multi-tesla superconducting "
        "magnet. Radiofrequency pulses tip bulk magnetization away from the longitudinal axis, and the decaying free "
        "induction signal is Fourier transformed into high-resolution chemical-shift spectra. Because local electron "
        "clouds partially shield each nucleus according to neighboring functional groups and through-bond J-couplings, "
        "chemists and structural biologists can determine complete three-dimensional molecular connectivity and protein "
        "backbone dynamics directly in liquid solution."
    ),
    (
        "Mycorrhizal fungi form ancient mutualistic symbioses with the roots of over eighty percent of terrestrial plant "
        "species, fundamentally reshaping nutrient cycling in forest and grassland soils. Microscopic fungal hyphae "
        "extend far beyond the root depletion zone, exploring narrow soil pores to absorb immobile phosphate ions, zinc, "
        "and capillary water that coarse root hairs cannot access efficiently. In exchange, host plants allocate up to "
        "a fifth of their photosynthetically fixed sucrose directly to fungal partners. Underground hyphal networks also "
        "bind mineral particles with glomalin glycoproteins, stabilizing soil aggregates against wind erosion and heavy "
        "rainstorms."
    ),
    (
        "In physical optics, thin-film interference occurs when light waves reflecting from the top and bottom interfaces "
        "of a transparent dielectric layer recombine with a relative phase shift determined by film thickness, refractive "
        "index, and angle of incidence. Quarter-wave anti-reflection coatings on camera lenses and eyeglasses engineer "
        "destructive interference across visible wavelengths so transmission exceeds ninety-nine percent per glass-air "
        "surface. Stacking dozens of alternating high- and low-index dielectric layers produces Bragg mirrors capable "
        "of reflecting over 99.999 percent of laser light at targeted frequencies without the ohmic absorption losses "
        "inherent to metallic silver or aluminum coatings."
    ),
    (
        "Adaptive immunity in vertebrates generates tailored protection against unfamiliar pathogens through somatic "
        "recombination of V, D, and J gene segments inside developing B and T lymphocytes. This combinatorial lottery "
        "creates billions of distinct antigen-receptor specificities before any infection ever occurs. When a foreign "
        "epitope binds a matching B-cell receptor alongside helper T-cell costimulation inside lymph-node germinal "
        "centers, activated clones proliferate rapidly and undergo somatic hypermutation followed by affinity selection. "
        "Long-lived memory cells and bone-marrow plasma cells persist for years afterward, enabling swift neutralizing "
        "antibody bursts upon re-exposure."
    ),
    (
        "Stellar nucleosynthesis explains the cosmic abundance pattern of chemical elements heavier than primordial "
        "hydrogen and helium forged during the first minutes after the Big Bang. Main-sequence stars fuse hydrogen into "
        "helium steadily in their cores via proton-proton chains or the CNO cycle until core fuel exhaustion triggers "
        "red-giant helium burning through the triple-alpha process into carbon and oxygen. Massive stars above eight "
        "solar masses proceed through successive carbon, neon, oxygen, and silicon burning shells up to an inert iron "
        "core whose gravitational collapse launches core-collapse supernovae, while neutron-star mergers synthesize "
        "rapid-neutron-capture heavy metals such as gold and platinum."
    ),
    (
        "Fluid boundary layers develop whenever viscous liquids or gases flow past solid walls because the no-slip "
        "condition pins fluid velocity to zero directly at the surface. At low Reynolds numbers, smooth laminar layers "
        "slide past one another with minimal skin-friction drag, but adverse pressure gradients along curved wings or "
        "diffuser walls can easily cause laminar separation bubbles. Transitioning to a turbulent boundary layer raises "
        "viscous shear slightly yet injects energetic outer-flow momentum down toward the wall, delaying flow separation "
        "dramatically — the exact aerodynamic mechanism by which dimples cut pressure drag on spinning golf balls."
    ),

    # =========================================================================
    # Domain 6: Multi-turn English Q&A, Tutorials & Practical Reasoning (16, EN)
    # =========================================================================
    (
        "User: Why does sliced bread turn stale faster inside the refrigerator than when kept sealed on the kitchen counter?\n"
        "Assistant: Bread staling is driven primarily by starch retrogradation rather than simple moisture evaporation. "
        "During baking, wheat starch granules absorb water and gelatinize into a soft amorphous gel. Once the loaf cools, "
        "amylopectin chains gradually realign into rigid crystalline lattices that expel water toward the crust and leave "
        "the crumb firm and dry. This recrystallization peaks sharply between zero and ten degrees Celsius — the exact "
        "temperature band of a household refrigerator. Keeping bread at room temperature slows retrogradation for two "
        "or three days, while freezing below minus eighteen degrees halts molecular rearrangement almost completely."
    ),
    (
        "User: How should an engineering team structure a post-incident review so participants report root causes honestly?\n"
        "Assistant: Start by establishing a strictly blameless norm: assume every responder acted reasonably given the "
        "dashboards, alerts, and runbooks visible at the moment. Reconstruct an objective minute-by-minute timeline "
        "covering initial symptom onset, detection lag, diagnostic hypotheses tested, mitigation steps, and full recovery. "
        "Distinguish contributing systemic factors — such as missing circuit breakers, silent retry storms, or untested "
        "failover scripts — from human error. End with three to five prioritized preventive actions assigned to named "
        "owners with concrete target dates, and review completion rates during monthly reliability meetings so lessons "
        "actually harden production systems."
    ),
    (
        "User: Can you explain why a rolling bicycle stays upright on its own even after a rider lets go of the handlebars?\n"
        "Assistant: Self-stability arises from a subtle partnership between steering geometry, front-fork mass distribution, "
        "and gyroscopic precession rather than any single effect alone. Most bicycles have positive trail, meaning the "
        "steering axis intersects the pavement slightly ahead of the front tire contact patch. Whenever the frame leans "
        "right, both upward ground-contact torque around the angled steering axis and the forward-offset mass of the fork "
        "automatically turn the front wheel toward the right. Steering into the fall curves the bicycle path underneath "
        "the center of mass, generating centrifugal righting torque that restores vertical balance above a critical speed."
    ),
    (
        "User: What is the practical trade-off between precision and recall when designing a clinical screening workflow?\n"
        "Assistant: Recall — also called sensitivity — measures the fraction of genuinely affected patients flagged "
        "correctly by the screen. For serious treatable conditions where missing a case carries severe harm, first-stage "
        "screening tests are intentionally tuned for very high recall even if that produces extra false positives. "
        "Precision measures the fraction of positive alerts that represent true cases; low precision overwhelms clinicians "
        "with unnecessary follow-up imaging or biopsies. In practice, medicine resolves this tension using two-stage "
        "pipelines: a fast, inexpensive, high-recall initial screen followed by a highly specific confirmatory diagnostic "
        "assay that maximizes final precision."
    ),
    (
        "User: Why do commercial airliners cruise near ten to twelve kilometers altitude instead of flying lower?\n"
        "Assistant: At ten to twelve kilometers above sea level, air density drops to roughly one-third of sea-level "
        "density, slashing parasitic aerodynamic drag at high subsonic cruise speeds and dramatically improving fuel "
        "economy per passenger-kilometer. High-bypass turbofan engines also achieve higher thermodynamic Carnot efficiency "
        "in ambient temperatures around minus fifty-five degrees Celsius, where cold intake air allows greater pressure "
        "ratios without exceeding turbine-blade metallurgical limits. Additionally, cruising near the tropopause keeps "
        "aircraft above most low-altitude convective clouds, icing layers, and turbulent weather fronts while offering "
        "favorable tailwind jet streams on eastbound crossings."
    ),
    (
        "User: How does double-entry bookkeeping catch clerical errors that simple single-entry ledgers routinely miss?\n"
        "Assistant: Double-entry accounting records every economic transaction as balanced debits and credits across at "
        "least two accounts so the fundamental identity Assets = Liabilities + Equity holds continuously. If a company "
        "pays cash for machinery, cash decreases by a credit while equipment increases by an identical debit; if a clerk "
        "mistypes one side or omits an entry, the trial balance immediately fails to sum to zero. Beyond arithmetic error "
        "detection, double-entry ledgers separate cash flow timing from accrual profitability, letting auditors trace "
        "receivables, depreciation schedules, and deferred revenue cleanly across fiscal quarters."
    ),
    (
        "User: When tuning a home espresso extraction, how do grind size, dose, and water temperature interact?\n"
        "Assistant: Finer coffee particles expose dramatically more surface area and pack into a tighter puck with higher "
        "hydraulic resistance, slowing shot flow and increasing total extraction yield. If a shot tastes sharply sour "
        "and thin, it is typically under-extracted, so grinding finer, raising brew temperature slightly toward ninety-"
        "three degrees Celsius, or extending the liquid yield ratio helps dissolve sweeter caramelized compounds. "
        "Conversely, astringent bitterness points to over-extraction or channeling through cracks in the puck; coarsening "
        "the grind slightly, distributing grounds evenly before tamping, and lowering water temperature restores balanced "
        "clarity."
    ),
    (
        "User: Why do modern bridges incorporate expansion joints and elastomeric bearings instead of being cast rigidly?\n"
        "Assistant: Steel and concrete decks expand and contract measurably between freezing winter nights and hot "
        "summer afternoons — a two-hundred-meter steel span can change length by more than fifteen centimeters across a "
        "sixty-degree seasonal swing. If both ends were bolted rigidly to concrete abutments, restrained thermal strain "
        "would generate enormous axial compressive and tensile forces capable of buckling girders or shearing anchor "
        "bolts. Modular finger-plate expansion joints accommodate longitudinal movement smoothly under wheel loads, "
        "while laminated neoprene bearings allow controlled horizontal slide and subtle girder rotation without cracking "
        "the supporting piers."
    ),
    (
        "User: What makes an A/B experiment on a consumer web product statistically misleading if checked every day?\n"
        "Assistant: Repeatedly inspecting a fixed-horizon p-value and stopping the test the first morning it crosses "
        "0.05 inflates the true false-positive rate dramatically — often from five percent to over twenty-five percent — "
        "because random walks naturally touch significance thresholds temporarily even when the treatment has zero real "
        "effect. Novelty bias and weekday-versus-weekend traffic cycles further skew early readings. Reliable teams "
        "either commit upfront to a power-calculated sample size spanning at least one or two full calendar weeks, or "
        "adopt sequential always-valid confidence boundaries specifically calibrated to permit continuous monitoring "
        "without inflating type-I error."
    ),
    (
        "User: How does a heat pump warm a house efficiently even when outdoor winter air feels cold?\n"
        "Assistant: Outdoor air at zero degrees Celsius still contains abundant thermal energy compared to absolute zero. "
        "A heat pump circulates a low-boiling refrigerant through an outdoor evaporator coil held even colder than the "
        "ambient air, allowing heat to flow spontaneously from outdoors into the evaporating fluid. An electric "
        "compressor then squeezes the vapor to high pressure and temperature before routing it through an indoor "
        "condenser coil that releases warmth into the room. Because electricity merely transports existing ambient heat "
        "rather than creating heat resistively from scratch, well-designed heat pumps deliver three to four units of "
        "indoor thermal energy per unit of electrical input."
    ),
    (
        "User: Why is wood seasoned for a full year before building fine furniture instead of milling freshly felled logs?\n"
        "Assistant: Freshly cut green timber holds free water inside cell cavities and bound water within cell walls, "
        "often exceeding sixty percent moisture content by dry weight. As lumber dries below the fiber saturation point "
        "near thirty percent, cell walls shrink anisotropically — roughly twice as much tangentially along growth rings "
        "as radially across them. Joining unseasoned boards causes glued panels to cup, warp, split along joints, and "
        "loosen tenons indoors as dry winter heating pulls moisture down toward eight percent. Slow air-drying followed "
        "by controlled kiln conditioning relieves internal stresses and stabilizes dimensions before final planing."
    ),
    (
        "User: How do noise-cancelling headphones silence airplane cabin rumble while letting human speech pass somewhat?\n"
        "Assistant: Active noise cancellation uses tiny external microphones to sample incoming acoustic pressure waves "
        "and digital signal processors to synthesize an inverted antiphase waveform played through the earcup driver "
        "milliseconds later. This destructive interference works remarkably well on steady, low-frequency periodic noise "
        "below roughly eight hundred hertz — such as jet engines, air-conditioning hum, and train tracks — because long "
        "wavelengths remain coherent across the earcup cavity. Sudden higher-frequency transients like human consonants "
        "have short wavelengths and unpredictable timing that outrun feedback loop latency, so headphones rely mainly on "
        "passive foam sealing to attenuate upper frequencies."
    ),
    (
        "User: What steps help prevent deadlock when multiple backend services update rows across several database tables?\n"
        "Assistant: The single most effective rule is enforcing a strict global lock acquisition ordering: whenever a "
        "transaction needs rows from both an orders table and an inventory table, every code path should lock tables "
        "and primary-key IDs in identical ascending order so circular wait cycles cannot form. Keep transactions short "
        "and never perform external HTTP calls or slow file I/O while holding row locks. Using optimistic concurrency "
        "control with version columns works well when contention is rare, and wrapping transactional writes in bounded "
        "idempotent retry handlers with randomized backoff recovers cleanly whenever the database engine aborts a "
        "deadlock victim."
    ),
    (
        "User: Why do mountain climbers acclimatize slowly over several days instead of ascending straight to five thousand meters?\n"
        "Assistant: Although oxygen remains twenty-one percent of dry air at high altitude, falling barometric pressure "
        "reduces the partial pressure driving oxygen across pulmonary alveoli into arterial blood. Ascending too rapidly "
        "triggers hypoxemia faster than the body can compensate, risking acute mountain sickness, cerebral edema, or "
        "pulmonary edema. Gradual climb-high-sleep-low staging gives chemoreceptors time to raise resting ventilation "
        "while kidneys excrete bicarbonate to offset respiratory alkalosis. Over days and weeks, erythropoietin "
        "stimulates red blood cell production and elevates 2,3-BPG levels, restoring aerobic capacity safely at extreme "
        "elevations."
    ),
    (
        "User: How can a small robotics team calibrate a stereo camera pair accurately for three-dimensional depth estimation?\n"
        "Assistant: Print a rigid planar checkerboard or AprilTag target with precisely measured square spacing and "
        "capture twenty-five to forty synchronized stereo image pairs covering all corners, tilt angles, and working "
        "distances of the field of view. First solve intrinsic focal lengths, principal points, and radial-tangential "
        "lens distortion coefficients independently for each camera, then run joint stereo bundle adjustment to estimate "
        "the rigid rotation and translation baseline linking left and right optical centers. Verify reprojection residuals "
        "stay below a third of a pixel and confirm rectified epipolar scanlines align horizontally before running dense "
        "disparity matching."
    ),
    (
        "User: Why does stainless steel resist rust in kitchens yet occasionally pit when exposed to warm salty brines?\n"
        "Assistant: Stainless steel owes its corrosion resistance to at least eleven percent alloyed chromium, which "
        "reacts spontaneously with atmospheric oxygen to form an invisible, self-healing chromium-oxide passive film "
        "merely a few nanometers thick. That protective barrier blocks further oxidation of the underlying iron in air "
        "and neutral freshwater. However, concentrated chloride ions in warm saltwater or acidic brines can penetrate "
        "microscopic flaws in the oxide film, creating localized oxygen-starved pits where hydrolysis lowers pH and "
        "accelerates drilling inward. Marine-grade 316 stainless adds two to three percent molybdenum specifically to "
        "stabilize the passive layer against chloride pitting."
    ),

    # =========================================================================
    # Domain 7: Multi-turn Spanish Q&A, Guías & Análisis Técnico (16, ES)
    # =========================================================================
    (
        "Usuario: Cual es la diferencia practica entre calibrar un sensor industrial de temperatura en un punto o en dos puntos?\n"
        "Asistente: La calibracion en un solo punto — por ejemplo sumergiendo la sonda en un bano de hielo fundente a "
        "cero grados Celsius — corrige unicamente el error sistematico de desplazamiento u offset constante. Es suficiente "
        "cuando la pendiente de respuesta del termopar o termorresistencia se mantiene estable y el equipo opera cerca "
        "de ese valor nominal. En cambio, la calibracion en dos puntos mide tanto el extremo inferior como el extremo "
        "superior del rango de trabajo, ajustando simultaneamente el desplazamiento y la ganancia lineal para eliminar "
        "derivas proporcionales causadas por envejecimiento del elemento sensor o resistencias parasitas del cableado."
    ),
    (
        "Usuario: Que factores tecnicos conviene evaluar antes de dimensionar un sistema solar fotovoltaico aislado en zona rural?\n"
        "Asistente: Empieza levantando un inventario realista del consumo diario en kilovatios hora y, muy importante, "
        "la potencia pico de arranque de motores como bombas de pozo o refrigeradores. Dimensiona el banco de baterias "
        "de litio hierro fosfato considerando entre dos y tres dias de autonomia nublada sin superar la profundidad de "
        "descarga recomendada por el fabricante. Verifica la inclinacion optima del tejado libre de sombras proyectadas "
        "por arboles o chimeneas durante el solsticio de invierno, elige un controlador de carga MPPT bien ventilado e "
        "instala un inversor de onda senoidal pura con protecciones de corriente continua y puesta a tierra certificada."
    ),
    (
        "Usuario: Como organizar un huerto urbano productivo en un balcon pequeno que recibe solo cuatro horas de sol directo?\n"
        "Asistente: Con cuatro horas de insolacion directa prosperan muy bien cultivos de hoja y raiz corta como espinaca, "
        "acelga, lechuga romana, rabanitos y hierbas aromaticas como perejil, cebollino, cilantro y menta. Utiliza "
        "contenedores de al menos veinticinco centimetros de profundidad con orificios generosos de drenaje inferior y "
        "una capa basal de arcilla expandida. Prepara un sustrato aireado mezclando fibra de coco, humus de lombriz y "
        "perlita en proporciones equilibradas para evitar encharcamientos, riega temprano en la manana para reducir "
        "hongos foliares y aplica acolchado fino que conserve la humedad entre riegos."
    ),
    (
        "Usuario: Por que los transformadores electricos de distribucion emiten un zumbido continuo aunque no tengan piezas moviles?\n"
        "Asistente: Ese sonido caracteristico proviene principalmente de la magnetostriccion del nucleo de acero al "
        "silicio laminado. Cada vez que el flujo magnetico alterno de cincuenta o sesenta hercios alcanza su maximo "
        "positivo y negativo, los dominios ferromagneticos se realinean provocando microexpansiones y contracciones "
        "mecanicas de las chapas metalicas a exactamente el doble de la frecuencia de red — cien o ciento veinte hercios "
        "mas sus armonicos pares. Ademas, las fuerzas electromagneticas de Lorentz entre bobinas adyacentes vibran con "
        "la corriente de carga. Los fabricantes reducen el ruido apretando firmemente los paquetes laminados, empleando "
        "acero de grano orientado e instalando apoyos antivibratorios de elastomero."
    ),
    (
        "Usuario: Que criterios permiten distinguir si una grieta en un muro de mamposteria es solo estetica o estructural?\n"
        "Asistente: Observa primero la geometria, el espesor y la evolucion temporal de la fisura. Las microfisuras "
        "capilares menores a medio milimetro que afectan solo al revoque superficial suelen deberse a retraccion hidraulica "
        "del mortero o cambios termicos estacionales sin comprometer la estabilidad. Por el contrario, las grietas "
        "diagonales escalonadas que atraviesan ladrillos y juntas a ambos lados del muro, superan dos o tres milimetros "
        "de abertura, se ensanchan cerca de dinteles o impiden cerrar puertas con normalidad suelen indicar asentamientos "
        "diferenciales de la cimentacion o sobrecargas cortantes, y exigen inspeccion inmediata de un ingeniero estructural."
    ),
    (
        "Usuario: Como elegir entre un motor electrico de induccion trifasico y uno sincrono de imanes permanentes para una bomba?\n"
        "Asistente: El motor asincrono de jaula de ardilla destaca por su robustez mecanica, bajo costo inicial, facil "
        "mantenimiento y posibilidad de arrancar directamente de red cuando la bomba trabaja a caudal constante pocas "
        "horas al dia. En cambio, un motor sincrono de imanes permanentes operado con variador de frecuencia elimina las "
        "perdidas electricas en el rotor y conserva eficiencias superiores al noventa y cuatro por ciento incluso a "
        "cargas parciales y velocidades reducidas. Para estaciones de bombeo continuas con demanda variable las "
        "veinticuatro horas, el ahorro energetico acumulado amortiza rapidamente la mayor inversion inicial del sistema "
        "sincrono."
    ),
    (
        "Usuario: Por que el aceite de oliva virgen extra se degrada tan rapido cuando se almacena en botellas transparentes?\n"
        "Asistente: El aceite virgen extra contiene clorofilas naturales que, al exponerse a luz visible o ultravioleta "
        "en presencia de oxigeno disuelto, actuan como fotosensibilizadores generando oxigeno singlete altamente reactivo. "
        "Este mecanismo de fotooxidacion rompe los acidos grasos insaturados en hidroperoxidos y aldehidos volatiles que "
        "producen notas rancias y destruyen los polifenoles antioxidantes en pocas semanas. Guardar el aceite en envases "
        "de vidrio oscuro, lata opaca o acero inoxidable hermético, lejos del calor de la estufa y con el minimo espacio "
        "de cabeza con aire, preserva intactos su frescor aromatico y su valor nutricional durante mas de un ano."
    ),
    (
        "Usuario: Que ventajas y limites tiene el uso de indices compuestos frente a indices individuales en bases de datos SQL?\n"
        "Asistente: Un indice compuesto sobre las columnas (cliente_id, fecha_pedido) permite resolver en un unico "
        "recorrido ordenado de arbol B tanto filtros exactos por cliente como rangos cronologicos o clasificaciones "
        "recientes sin operaciones costosas de ordenamiento en memoria. Sin embargo, sigue estrictamente la regla del "
        "prefijo izquierdo: una consulta que filtre unicamente por fecha_pedido rara vez aprovecha ese indice de forma "
        "eficiente. Ademas, cada indice adicional acelera lecturas selectivas pero penaliza inserciones y actualizaciones "
        "porque el motor debe mantener sincronizadas multiples estructuras en disco y registro transaccional."
    ),
    (
        "Usuario: Como funciona la liofilizacion de alimentos y por que conserva mejor la textura que el secado con aire caliente?\n"
        "Asistente: En el secado convectivo convencional, la evaporacion liquida genera fuerzas capilares que colapsan "
        "las paredes celulares, encogen el producto y degradan vitaminas termolabiles por exposicion prolongada al calor. "
        "La liofilizacion evita la fase liquida por completo: primero congela rapidamente el alimento por debajo de su "
        "punto eutectico formando microcristales de hielo y luego reduce la presion en camara de vacio por debajo del "
        "punto triple del agua. Al aportar un calor suave controlado, el hielo sublima directamente a vapor dejando una "
        "estructura porosa rigida que preserva aromas, color y forma original y se rehidrata casi instantaneamente."
    ),
    (
        "Usuario: Que medidas practicas reducen el consumo electrico de un cuarto de servidores pequeno sin comprar aire nuevo?\n"
        "Asistente: Primero elimina la mezcla de aire frio y aire caliente organizando los gabinetes en pasillos frios y "
        "calientes claramente separados, cerrando todos los huecos vacios de los bastidores con paneles ciegos y sellando "
        "pasacables del piso tecnico. Revisa la temperatura de consigna: subir el suministro de dieciocho a veintitres "
        "grados Celsius suele mantenerse dentro de los margenes seguros de los equipos modernos y reduce el trabajo del "
        "compresor entre un quince y un veinticinco por ciento. Por ultimo, consolida servidores subutilizados mediante "
        "virtualizacion y limpia periodicamente filtros y serpentines para evitar caidas de presion innecesarias."
    ),
    (
        "Usuario: Por que los terremotos profundos suelen percibirse en regiones muy amplias pero causan menos danos locales?\n"
        "Asistente: Cuando la ruptura de una falla ocurre a varios cientos de kilometros de profundidad dentro de una "
        "placa subducida, las ondas sismicas viajan hacia la superficie a traves del manto rigido con baja atenuacion, "
        "irradiando energia sobre un radio geografico enorme. No obstante, la gran distancia hipocentral provoca una "
        "expansion geometrica considerable de la onda y filtra las frecuencias mas altas antes de alcanzar los edificios "
        "en superficie, reduciendo las aceleraciones pico del terreno. En contraste, un sismo superficial de magnitud "
        "moderada a diez kilometros de profundidad concentra ondas superficiales intensas directamente bajo zonas urbanas."
    ),
    (
        "Usuario: Como disenar una estrategia de copias de seguridad que resista tanto fallos de disco como ataques de ransomware?\n"
        "Asistente: Aplica la regla 3-2-1-1: conserva tres copias de los datos criticos en al menos dos medios distintos, "
        "manteniendo una copia fuera de las instalaciones fisicas y al menos una copia inmutable o desconectada de red. "
        "La inmutabilidad basada en bloqueo de objetos impide que incluso un atacante con credenciales administrativas "
        "comprometidas borre o cifre instantaneas historicas antes de su fecha de retencion. Igual de decisivo es "
        "ejecutar simulacros automatizados de restauracion trimestrales midiendo el tiempo real de recuperacion, pues "
        "un respaldo cuya integridad nunca se verifica en un entorno limpio no ofrece garantias reales."
    ),
    (
        "Usuario: Que explica que las carreteras de concreto hidraulico duren mas anos pero requieran juntas de contraccion?\n"
        "Asistente: Los pavimentos rigidos de hormigon distribuyen las cargas de ejes pesados sobre una superficie amplia "
        "de la subbase gracias a su elevado modulo de elasticidad, resistiendo deformaciones permanentes como el "
        "ahuellamiento tipico del asfalto bajo climas calurosos. Sin embargo, al fraguar y perder humedad el cemento "
        "experimenta retraccion de secado que, sumada a los gradientes termicos entre el dia y la noche, induce tensiones "
        "de traccion en una losa continua. Aserrar juntas transversales controladas cada cuatro o cinco metros induce "
        "fisuras limpias en ubicaciones previstas y conectadas mediante pasadores de acero que transfieren carga entre losas."
    ),
    (
        "Usuario: Cuales son las diferencias clave entre ventilacion mecanica de simple flujo y de doble flujo con recuperacion?\n"
        "Asistente: Un sistema de simple flujo extrae aire viciado de banos y cocinas creando una ligera depresion que "
        "obliga al aire exterior a entrar por rejillas en dormitorios y salas sin tratamiento termico previo, lo cual "
        "incrementa las perdidas de calefaccion en invierno. La ventilacion de doble flujo impulsa aire fresco filtrado "
        "y extrae aire interior a traves de un intercambiador de calor aire-aire de placas contracorriente donde ambos "
        "caudales transfieren energia termica sin mezclarse fisicamente. De este modo se recupera hasta un ochenta y cinco "
        "por ciento del calor saliente mientras se retienen particulas finas y polen exterior."
    ),
    (
        "Usuario: Por que conviene equilibrar el pH y la alcalinidad total de una piscina antes de ajustar la dosis de cloro?\n"
        "Asistente: El poder desinfectante del cloro libre depende directamente de la fraccion que permanece en forma de "
        "acido hipocloroso frente al ion hipoclorito mucho menos activo. Cuando el pH sube por encima de 7.8, la mayor "
        "parte del cloro se disocia a hipoclorito perdiendo mas de la mitad de su eficacia bactericida y favoreciendo "
        "incrustaciones calcareas turbias. La alcalinidad total actua como amortiguador quimico que evita oscilaciones "
        "bruscas del pH tras lluvias o aportes de producto; estabilizar primero la alcalinidad entre ochenta y ciento "
        "veinte partes por millon permite mantener el pH firme cerca de 7.3 con menos consumo quimico."
    ),
    (
        "Usuario: Que criterios ergonomicos ayudan a prevenir fatiga visual y cervical al trabajar muchas horas frente a monitores?\n"
        "Asistente: Coloca el borde superior de la pantalla aproximadamente a la altura de los ojos y a una distancia "
        "equivalente al brazo extendido para evitar flexion cervical sostenida hacia abajo o inclinacion excesiva hacia "
        "atras. Orienta el escritorio perpendicular a las ventanas para minimizar deslumbramientos directos y reflejos "
        "especulares sobre el panel, ajustando el brillo del monitor a un nivel cercano a la iluminancia ambiental de la "
        "habitacion. Aplica pausas breves cada veinte minutos enfocando un objeto lejano durante veinte segundos para "
        "relajar el musculo ciliar y alterna posturas sentado y de pie cuando sea posible."
    ),

    # =========================================================================
    # Domain 8: Economics, History, Linguistics, Arts & Narrative (16, EN + ES)
    # =========================================================================
    (
        "In modern macroeconomics, central banks adjust short-term nominal policy rates to anchor long-run inflation "
        "expectations while cushioning sharp contractions in aggregate employment and household consumption. Because "
        "monetary transmission operates through bank lending standards, mortgage refinancing, exchange rates, and asset "
        "valuations with variable lags of four to eight quarters, policymakers cannot rely solely on headline consumer "
        "price indexes. Instead, monetary committees cross-check trimmed-mean core inflation, unit labor costs, bond "
        "breakeven spreads, and forward guidance credibility so tightening cycles cool overheating demand without "
        "triggering unnecessary credit freezes."
    ),
    (
        "The invention of movable metal type in fifteenth-century Mainz lowered the marginal cost of reproducing books "
        "by more than an order of magnitude within a single generation. Beyond expanding literacy across urban merchant "
        "classes, print workshops standardized spelling, punctuation, anatomical illustrations, and astronomical tables "
        "that hand-copying scribes had inadvertently mutated over centuries. Scholars in distant universities could "
        "finally inspect identical numbered diagrams and cross-reference shared page citations, accelerating error "
        "correction and establishing the cumulative collaborative feedback loops that underpinned the Scientific Revolution."
    ),
    (
        "Historical linguistics reconstructs unattested ancestral languages by applying the comparative method to "
        "systematic sound correspondences across related daughter tongues. Because phonological shifts such as Grimm law "
        "in Proto-Germanic operate with remarkable regularity across entire vocabularies rather than random isolated "
        "words, linguists distinguish shared inheritance from later loanwords borrowed through trade or conquest. "
        "Combining morphological paradigms, basic core lexicon comparisons, and archaeological radiocarbon dates enables "
        "researchers to map ancient human migrations across Eurasia, Oceania, and the Americas with converging lines of "
        "evidence."
    ),
    (
        "Supply-chain resilience gained renewed boardroom priority after global port bottlenecks and semiconductor "
        "shortages revealed the hidden fragility of pure just-in-time inventory policies. Holding razor-thin safety stock "
        "minimizes working capital during calm years yet leaves assembly lines defenseless when a single tier-three "
        "chemical plant or maritime canal shuts down unexpectedly. Forward-looking manufacturers now map multi-tier "
        "supplier dependencies explicitly, qualify dual regional sources for long-lead components, standardize circuit "
        "footprints to ease part substitution, and hold strategic buffer inventories selectively at high-risk chokepoints."
    ),
    (
        "Counterpoint in Baroque polyphonic music weaves two or more melodically independent vocal or instrumental lines "
        "that sound coherent individually while producing rich harmonic progressions vertically. Composers such as "
        "Johann Sebastian Bach balanced strict voice-leading rules — avoiding parallel fifths and octaves that blur "
        "line independence — with expressive suspensions that create brief dissonances resolved cleanly on weak beats. "
        "In a fugue, a concise melodic subject enters successively across voices in tonic and dominant keys before "
        "undergoing inversion, augmentation, and stretto overlap toward a climactic cadence."
    ),
    (
        "Urban transit planners evaluate rail and bus rapid transit corridors not merely by top vehicle speed but by "
        "end-to-end door-to-door travel reliability, headway frequency, and station catchment walkability. High-frequency "
        "lines running every five minutes eliminate the cognitive burden of memorizing timetables and make transfers "
        "between trunk corridors seamless. Dedicated bus lanes enforced by cameras, off-board fare collection, and level "
        "boarding doors slash station dwell times dramatically, allowing surface transit networks to move ten times more "
        "commuters per lane-hour than private single-occupancy automobiles."
    ),
    (
        "Behavioral economics demonstrates that real human decision-makers depart predictably from textbook rational "
        "utility maximization when facing uncertainty, complex choices, or intertemporal trade-offs. Prospect theory "
        "captures two pervasive regularities: individuals evaluate outcomes relative to a shifting reference point rather "
        "than absolute wealth, and losses loom roughly twice as large psychologically as equivalent gains. Thoughtful "
        "choice architecture — such as automatic retirement savings enrollment with effortless opt-out — leverages status-"
        "quo inertia ethically to improve long-term household financial security without restricting personal freedom."
    ),
    (
        "The evening fog crept off the harbor just as the lighthouse keeper climbed the iron spiral staircase for his "
        "final check of the Fresnel lens bearings. Below the headland, fishing trawlers blinked amber mast lights in slow "
        "procession toward the breakwater while salt spray hissed against the granite seawall. He logged barometric "
        "pressure in the leather-bound ledger, noting a sharp six-millibar drop since noon that promised gale-force "
        "gusts before midnight. Pulling his wool coat tight around his collar, he switched on the auxiliary generator "
        "and listened until its steady thrum settled beneath the rising wind."
    ),
    (
        "La teoria economica de los bienes comunes analiza por que recursos compartidos de acceso abierto — como "
        "pesquerias costeras, pastizales comunales o acuiferos subterraneos — corren el riesgo de sobreexplotacion "
        "cuando cada usuario captura el beneficio privado inmediato mientras reparte el desgaste ecologico entre todos. "
        "Sin embargo, los estudios empiricos de Elinor Ostrom demostraron que muchas comunidades locales evitan ese "
        "deterioro sin privatizar el recurso ni depender exclusivamente de burocracias centrales. Reglas claras de "
        "pertenencia, vigilancia mutua de bajo costo, sanciones graduales y foros locales de arbitraje permiten gestionar "
        "sistemas complejos de forma sostenible durante siglos."
    ),
    (
        "La ruta comercial del Galeon de Manila conecto regularmente durante dos siglos y medio los puertos de Acapulco "
        "y Cavite, articulando el primer circuito mercantil verdaderamente global entre Asia, America y Europa. A traves "
        "del Pacifico viajaban sedas chinas, porcelanas de Jingdezhen, especias molucas, marfiles tallados y lacas, "
        "intercambiados principalmente por plata acunada en las casas de moneda de Mexico y Potosi. Mas alla de su "
        "impacto monetario, aquel intercambio continuo traslado plantas agricolas, tecnicas textiles, palabras cotidianas "
        "y formas artisticas que dejaron una huella duradera a ambos lados del oceano."
    ),
    (
        "En filosofia de la ciencia, Karl Popper propuso la falsabilidad como criterio de demarcacion entre teorias "
        "empiricas y afirmaciones inmunes a toda refutacion observacional. Segun este enfoque, ningun numero finito de "
        "confirmaciones demuestra definitivamente una ley universal, pero una sola prediccion arriesgada desmentida por "
        "un experimento bien controlado obliga a revisar o descartar la hipotesis. Posteriormente, historiadores como "
        "Thomas Kuhn matizaron este cuadro mostrando que las comunidades cientificas operan durante largos periodos "
        "dentro de paradigmas consolidados hasta que anomalias persistentes desencadenan revoluciones conceptuales."
    ),
    (
        "La conservacion del patrimonio sonoro y cinematografico en soportes magneticos y peliculas de nitrato enfrenta "
        "una carrera contrarreloj debido a la hidrolisis del acetato, conocida como sindrome del vinagre, y al "
        "desprendimiento del aglutinante en cintas antiguas. Los archivos nacionales digitalizan sistematicamente bobinas "
        "originales mediante escaneres opticos sin arrastre dentado que capturan fotograma a fotograma en alta resolucion "
        "sin someter la emulsion fragil a tensiones mecanicas. Las copias maestras sin compresion con perdida se almacenan "
        "con sumas de verificacion criptograficas y metadatos tecnicos completos para garantizar su legibilidad futura."
    ),
    (
        "Al abrir las contraventanas de madera al amanecer, el taller de lutheria olia intensamente a resina de pino, "
        "virutas frescas de abeto y barniz de goma laca secandose junto a la ventana norte. Sobre el banco de trabajo "
        "descansaba la tapa armonica de un violonchelo a medio tallar, marcada con finas curvas de nivel a lapiz que "
        "indicaban los espesores exactos cerca del puente y los bordes. El artesano tomo el cepillo de bronce del tamano "
        "de un pulgar, golpeo suavemente la madera con los nudillos para escuchar la frecuencia fundamental y continuo "
        "rebajando decimas de milimetro con paciencia silenciosa."
    ),
    (
        "La teoria de juegos estrategicos estudia situaciones donde el resultado obtenido por cada participante depende "
        "simultaneamente de sus propias elecciones y de las decisiones adoptadas por los demas actores. En el dilema del "
        "prisionero jugado una sola vez, la estrategia dominante individual conduce a un equilibrio de Nash colectivamente "
        "ineficiente donde ambos jugadores salen perjudicados frente a la cooperacion mutua. Sin embargo, cuando la "
        "interaccion se repite indefinidamente con suficiente valoracion del futuro, estrategias reciprocas como ojo por "
        "ojo sostienen acuerdos cooperativos estables en mercados, tratados ambientales y negociaciones laborales."
    ),
    (
        "El diseno tipografico contemporaneo distingue cuidadosamente entre familias destinadas a titulares de exhibicion "
        "y fuentes concebidas para lectura continua prolongada en impresos o pantallas de alta densidad. Una buena letra "
        "de texto ofrece contraformas abiertas, altura de equis generosa, modulacion moderada entre trazos gruesos y "
        "finos y un espaciado ritmico que evita tanto manchas oscuras como canales blancos verticales en el parrafo. "
        "Ademas, el ajuste optico fino de pares de kerning y las proporciones especificas para tamanos pequenos garantizan "
        "fatiga minima cuando el lector recorre miles de palabras seguidas."
    ),
    (
        "The archaeological excavation of Pompeii and Herculaneum preserved an extraordinarily detailed cross-section of "
        "first-century Roman urban life sealed instantaneously beneath volcanic ash and pyroclastic surges from Mount "
        "Vesuvius in 79 CE. Unlike monumental histories written largely by aristocratic senators, the streets of Pompeii "
        "reveal election graffiti painted on plaster walls, bread loaves carbonized inside commercial ovens, wax tablets "
        "recording modest auctions, and fast-food thermopolium counters inlaid with colorful marble slabs. Modern "
        "non-invasive synchrotron imaging now reads fragile carbonized papyrus scrolls from Herculaneum without physically "
        "unrolling them."
    ),
]

ALL_128_PASSAGES: list[str] = CORPUS_PART_1 + CORPUS_PART_2


def verify_dual_zero_leakage(
    passages: Sequence[str],
    official_prompts: Sequence[str],
    heldout_prompts: Sequence[str],
    ngram_n: int = 4,
) -> dict:
    """Verifica estrictamente 0 solapamientos de 4-gramas contra official_prompts (4) y heldout_prompts (16)."""
    def _words(s: str) -> list[str]:
        return re.findall(r"[a-z0-9_]+", s.lower())

    def _ngrams(texts: Sequence[str]) -> set[tuple[str, ...]]:
        out: set[tuple[str, ...]] = set()
        for t in texts:
            ws = _words(t)
            for i in range(len(ws) - ngram_n + 1):
                out.add(tuple(ws[i : i + ngram_n]))
        return out

    off_ng = _ngrams(official_prompts)
    ho_ng = _ngrams(heldout_prompts)

    off_hits = []
    ho_hits = []
    for idx, p in enumerate(passages):
        ws = _words(p)
        for i in range(len(ws) - ngram_n + 1):
            ng = tuple(ws[i : i + ngram_n])
            if ng in off_ng:
                off_hits.append((idx, " ".join(ng)))
            if ng in ho_ng:
                ho_hits.append((idx, " ".join(ng)))

    assert len(off_hits) == 0, f"OVERLAP con official prompts: {off_hits[:10]}"
    assert len(ho_hits) == 0, f"OVERLAP con heldout prompts: {ho_hits[:10]}"
    return {
        "passages": len(passages),
        "ngram_n": ngram_n,
        "official_prompts_checked": len(official_prompts),
        "heldout_prompts_checked": len(heldout_prompts),
        "overlaps_official": 0,
        "overlaps_heldout": 0,
        "leakage_free": True,
    }


def build_v41_calibration_batches(
    tok,
    official_prompts: Sequence[str],
    heldout_cache_path: str,
    seq_len: int = 128,
    n_train: int = 112,
    n_val: int = 16,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """
    Tokeniza los 128 pasajes limpios en [n_train, seq_len] y [n_val, seq_len] con validacion
    anti-leakage doble (contra los 4 prompts oficiales + 16 pasajes held-out del auditor).
    Usa estratificacion determinista (2 pasajes de cada uno de los 8 dominios para val interna).
    """
    if os.path.isfile(heldout_cache_path):
        ho_cache = torch.load(heldout_cache_path, map_location="cpu", weights_only=False)
        ho_prompts = list(ho_cache["prompts"])
        del ho_cache
    else:
        # Esta comprobación solo compara textos. El auditor ya publica los 16 originales.
        from audit_vida_v04 import HELDOUT_BENCHMARK
        ho_prompts = [item["text"] for item in HELDOUT_BENCHMARK]
        assert len(ho_prompts) == 16

    leak_chk = verify_dual_zero_leakage(ALL_128_PASSAGES, official_prompts, ho_prompts, ngram_n=4)
    assert len(ALL_128_PASSAGES) == 128
    assert n_train + n_val <= 128

    # Seleccionar val interna estratificada (los ultimos 2 de cada bloque de 16 -> 16 val, 112 train)
    if n_val > 0:
        val_indices = []
        train_indices = []
        per_dom_val = n_val // 8
        for dom in range(8):
            base = dom * 16
            for k in range(16):
                if k >= 16 - per_dom_val:
                    val_indices.append(base + k)
                else:
                    train_indices.append(base + k)
    else:
        train_indices = list(range(len(ALL_128_PASSAGES)))
        val_indices = []

    raw_lens = [int(tok(p, add_special_tokens=False, return_tensors="pt").input_ids.numel()) for p in ALL_128_PASSAGES]
    sep_ids = tok("\n\n", add_special_tokens=False, return_tensors="pt").input_ids[0]

    def _pack_split(indices: list[int], n_seqs: int) -> tuple[torch.Tensor, int]:
        if n_seqs == 0:
            return torch.empty((0, seq_len), dtype=torch.long), 0
        chunks = []
        for k_i, idx in enumerate(indices):
            ids = tok(ALL_128_PASSAGES[idx], add_special_tokens=False, return_tensors="pt").input_ids[0]
            chunks.append(ids)
            if k_i + 1 < len(indices):
                chunks.append(sep_ids)
        stream = torch.cat(chunks, dim=0)
        avail = int(stream.numel())
        need = n_seqs * seq_len
        assert avail >= need, f"Split tiene {avail} tokens < {need} necesarios (0 repeticion)"
        return stream[:need].reshape(n_seqs, seq_len).contiguous(), avail

    train_ids, train_avail = _pack_split(train_indices, n_train)
    val_ids, val_avail = _pack_split(val_indices, n_val)
    meta = {
        "packing": "clean_within_split_no_repeat",
        "n_train_seqs": n_train,
        "n_val_seqs": n_val,
        "seq_len": seq_len,
        "train_tokens": int(train_ids.numel()),
        "val_tokens": int(val_ids.numel()),
        "train_unique_pool_tokens": train_avail,
        "val_unique_pool_tokens": val_avail,
        "min_raw_passage_tokens": int(min(raw_lens)),
        "median_raw_passage_tokens": int(sorted(raw_lens)[len(raw_lens) // 2]),
        "total_unique_corpus_tokens": int(sum(raw_lens)),
        "leakage_check": leak_chk,
    }
    return train_ids, val_ids, meta
