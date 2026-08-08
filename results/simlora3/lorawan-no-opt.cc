/*
 * LoRaWAN — Baseline Sem Otimização
 *
 * Parâmetros de parametros.md:
 *   50 EDs, 1 GW, área 10 km × 10 km (disco raio 5000 m)
 *   Random Walk: v = 1.5 m/s, intervalo de mudança = 10 s (λ = 0.1 Hz)
 *   Canal: log-normal shadowing (n = 2.75, σ = 8 dB, ref 1 m = 7.7 dB)
 *   SF atribuído por distância ao GW (SF7..SF12), TP fixo = 14 dBm
 *   ADR: desabilitado — sem nenhuma otimização
 *   Payload: 20 bytes, BW: 125 kHz, CR: 4/5
 *   Energia: SX1272/RN2483, V = 3.3 V
 *     RX = 11.2 mA, sleep = 0.0015 mA, standby = 1.4 mA, TX@14dBm = 38 mA
 *   Piso de ruído: kTBF = k·T·B·NF = −116.9 dBm
 *     (k=1.38e-23, T=294.15 K, B=125 kHz, NF=6 dB)
 *   Simulação: 3600 s, seed = 42
 *
 * Saída:
 *   — Resumo formatado no terminal
 *   — results/lorawan-no-opt-results.csv (métricas globais + por dispositivo)
 */

#include "ns3/basic-energy-source-helper.h"
#include "ns3/basic-energy-source.h"
#include "ns3/boolean.h"
#include "ns3/class-a-end-device-lorawan-mac.h"
#include "ns3/command-line.h"
#include "ns3/double.h"
#include "ns3/end-device-lora-phy.h"
#include "ns3/end-device-lorawan-mac.h"
#include "ns3/gateway-lora-phy.h"
#include "ns3/lora-channel.h"
#include "ns3/lora-helper.h"
#include "ns3/lora-net-device.h"
#include "ns3/lora-phy-helper.h"
#include "ns3/lora-radio-energy-model-helper.h"
#include "ns3/lorawan-mac-helper.h"
#include "ns3/mobility-helper.h"
#include "ns3/mobility-model.h"
#include "ns3/node-container.h"
#include "ns3/periodic-sender-helper.h"
#include "ns3/pointer.h"
#include "ns3/propagation-delay-model.h"
#include "ns3/propagation-loss-model.h"
#include "ns3/random-variable-stream.h"
#include "ns3/rectangle.h"
#include "ns3/rng-seed-manager.h"
#include "ns3/simulator.h"
#include "ns3/string.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <map>
#include <numeric>
#include <set>
#include <vector>

using namespace ns3;
using namespace lorawan;

NS_LOG_COMPONENT_DEFINE("LorawanNoOpt");

// ── Parâmetros (sobrepõe via linha de comando) ────────────────────────────────
static int    g_nDevices    = 50;
static int    g_nGateways   = 1;
static double g_radius      = 5000.0;  // m  — disco representando 10km×10km
static double g_simTime     = 3600.0;  // s
static int    g_appPeriod   = 120;     // s  — TX a cada 2 min (30 pkts/h/ED)
static int    g_seed        = 42;
static double g_plExp       = 2.75;    // expoente log-distance (rural/suburbano)
static double g_shadowSigma = 8.0;     // dB — desvio-padrão shadowing
static double      g_txPower  = 14.0;    // dBm — potência TX (EU868 máximo)
static double      g_gwHeight = 30.0;    // m
static double      g_edHeight = 1.5;     // m
static std::string g_outFile  = "results/lorawan-no-opt-results.csv";
static bool        g_static   = false;   // true = ConstantPosition, false = RandomWalk
// Piso de ruído: kTBF = k·T·B·NF → −116.9 dBm
static const double kNoiseFloorDbm = -116.9;

// ── Estado global dos contadores ─────────────────────────────────────────────
static std::vector<int>        g_sent;      // pkts enviados por dispositivo
static std::vector<int>        g_recv;      // pkts recebidos pelo GW por dispositivo
static std::map<uint64_t, int> g_uidToDev;  // UID do pacote → índice do dispositivo
static std::set<uint64_t>      g_recvUids;  // UIDs já contabilizados (dedup multi-GW)
static int                     g_coll      = 0;  // perdidos por interferência
static int                     g_noRecv    = 0;  // perdidos por falta de demoduladores
static int                     g_underSens = 0;  // perdidos por sinal abaixo da sensibilidade
static std::set<uint64_t>      g_lostUids;  // UIDs já contabilizados nas perdas

// ── Callbacks de rastreamento ─────────────────────────────────────────────────

static void
OnTxStart(int devIdx, Ptr<const Packet> pkt, uint32_t /* freq */)
{
    g_sent[devIdx]++;
    g_uidToDev[pkt->GetUid()] = devIdx;
}

static void
OnGwRecv(Ptr<const Packet> pkt, uint32_t /* freq */)
{
    uint64_t uid = pkt->GetUid();
    if (g_recvUids.count(uid))
        return;
    g_recvUids.insert(uid);
    auto it = g_uidToDev.find(uid);
    if (it != g_uidToDev.end())
        g_recv[it->second]++;
}

static void
OnCollision(Ptr<const Packet> pkt, uint32_t /* freq */)
{
    if (g_lostUids.insert(pkt->GetUid()).second)
        g_coll++;
}

static void
OnNoReceivers(Ptr<const Packet> pkt, uint32_t /* freq */)
{
    if (g_lostUids.insert(pkt->GetUid()).second)
        g_noRecv++;
}

static void
OnUnderSensitivity(Ptr<const Packet> pkt, uint32_t /* freq */)
{
    if (g_lostUids.insert(pkt->GetUid()).second)
        g_underSens++;
}

// ── Main ──────────────────────────────────────────────────────────────────────
int
main(int argc, char* argv[])
{
    CommandLine cmd(__FILE__);
    cmd.AddValue("nDevices",   "Número de end devices",          g_nDevices);
    cmd.AddValue("radius",     "Raio do deployment (m)",         g_radius);
    cmd.AddValue("simTime",    "Duração da simulação (s)",       g_simTime);
    cmd.AddValue("appPeriod",  "Período de transmissão (s)",     g_appPeriod);
    cmd.AddValue("seed",       "Semente aleatória",              g_seed);
    cmd.AddValue("plExp",      "Expoente de perda log-distance", g_plExp);
    cmd.AddValue("shadowSigma","Desvio do shadowing (dB)",       g_shadowSigma);
    cmd.AddValue("txPower",    "Potência TX (dBm)",              g_txPower);
    cmd.AddValue("outFile",    "Arquivo de saída CSV",           g_outFile);
    cmd.AddValue("static",    "Nós estáticos (sem mobilidade)", g_static);
    cmd.Parse(argc, argv);

    RngSeedManager::SetSeed(g_seed);
    RngSeedManager::SetRun(g_seed);

    // ── Canal: log-distance + shadowing log-normal ────────────────────────────
    // PL(d) = 7.7 + 10·n·log10(d) + X_σ   [dB], X_σ ~ N(0, σ²)
    auto logDist = CreateObject<LogDistancePropagationLossModel>();
    logDist->SetPathLossExponent(g_plExp);
    logDist->SetReference(1.0, 7.7);  // PL(1 m) = 7.7 dB @ 868 MHz

    auto shadow = CreateObject<RandomPropagationLossModel>();
    auto rv     = CreateObject<NormalRandomVariable>();
    rv->SetAttribute("Mean",     DoubleValue(0.0));
    rv->SetAttribute("Variance", DoubleValue(g_shadowSigma * g_shadowSigma));
    shadow->SetAttribute("Variable", PointerValue(rv));
    logDist->SetNext(shadow);

    auto delay   = CreateObject<ConstantSpeedPropagationDelayModel>();
    auto channel = CreateObject<LoraChannel>(Ptr<PropagationLossModel>(logDist), delay);

    // ── Helpers ───────────────────────────────────────────────────────────────
    LoraPhyHelper phyHelper;
    phyHelper.SetChannel(channel);

    LorawanMacHelper macHelper;
    macHelper.SetRegion(LorawanMacHelper::ALOHA);  // sem restrição de duty cycle

    LoraHelper loraHelper;

    // ── End Devices ───────────────────────────────────────────────────────────
    NodeContainer endDevices;
    endDevices.Create(g_nDevices);

    // Posição inicial: disco uniforme raio 5000 m centrado na origem
    MobilityHelper mobED;
    mobED.SetPositionAllocator("ns3::UniformDiscPositionAllocator",
                               "rho", DoubleValue(g_radius),
                               "X",   DoubleValue(0.0),
                               "Y",   DoubleValue(0.0));

    if (g_static)
    {
        mobED.SetMobilityModel("ns3::ConstantPositionMobilityModel");
    }
    else
    {
        // Random Walk 2D — v = 1.5 m/s, muda direção a cada 10 s (λ = 0.1 Hz)
        mobED.SetMobilityModel(
            "ns3::RandomWalk2dMobilityModel",
            "Mode",   StringValue("Time"),
            "Time",   StringValue("10s"),
            "Speed",  StringValue("ns3::ConstantRandomVariable[Constant=1.5]"),
            "Bounds", RectangleValue(Rectangle(-g_radius, g_radius,
                                               -g_radius, g_radius)));
    }
    mobED.Install(endDevices);

    // Define altura dos EDs (1.5 m conforme parametros.md)
    for (auto it = endDevices.Begin(); it != endDevices.End(); ++it)
    {
        auto mob = (*it)->GetObject<MobilityModel>();
        Vector pos = mob->GetPosition();
        pos.z = g_edHeight;
        mob->SetPosition(pos);
    }

    phyHelper.SetDeviceType(LoraPhyHelper::ED);
    macHelper.SetDeviceType(LorawanMacHelper::ED_A);
    NetDeviceContainer edDevs = loraHelper.Install(phyHelper, macHelper, endDevices);

    // ── Gateway (centro da área, altura 30 m) ─────────────────────────────────
    NodeContainer gateways;
    gateways.Create(g_nGateways);

    auto gwAlloc = CreateObject<ListPositionAllocator>();
    gwAlloc->Add(Vector(0.0, 0.0, g_gwHeight));

    MobilityHelper mobGW;
    mobGW.SetPositionAllocator(gwAlloc);
    mobGW.SetMobilityModel("ns3::ConstantPositionMobilityModel");
    mobGW.Install(gateways);

    phyHelper.SetDeviceType(LoraPhyHelper::GW);
    macHelper.SetDeviceType(LorawanMacHelper::GW);
    loraHelper.Install(phyHelper, macHelper, gateways);

    // ── SF por distância ao GW (mínimo SF para comunicação) ──────────────────
    LorawanMacHelper::SetSpreadingFactorsUp(endDevices, gateways, channel);

    // ── Inicializa contadores e configura cada dispositivo ────────────────────
    g_sent.assign(g_nDevices, 0);
    g_recv.assign(g_nDevices, 0);

    std::vector<uint8_t> assignedSf(g_nDevices);
    std::vector<double>  distToGw(g_nDevices);
    Vector gwPos = gateways.Get(0)->GetObject<MobilityModel>()->GetPosition();

    for (int i = 0; i < g_nDevices; ++i)
    {
        auto nd  = DynamicCast<LoraNetDevice>(endDevices.Get(i)->GetDevice(0));
        auto phy = DynamicCast<EndDeviceLoraPhy>(nd->GetPhy());
        auto mac = DynamicCast<ClassAEndDeviceLorawanMac>(nd->GetMac());

        // Sem otimização: ADR desabilitado, TP fixo em 14 dBm
        mac->SetAttribute("ADR", BooleanValue(false));
        mac->SetTransmissionPowerDbm(static_cast<int>(g_txPower));

        // Lê SF atribuído por SetSpreadingFactorsUp
        assignedSf[i] = mac->GetSfFromDataRate(mac->GetDataRate());

        // Distância inicial ao GW (para cálculo analítico de SNR)
        Vector edPos = endDevices.Get(i)->GetObject<MobilityModel>()->GetPosition();
        double dx = edPos.x - gwPos.x;
        double dy = edPos.y - gwPos.y;
        distToGw[i] = std::sqrt(dx * dx + dy * dy);

        // Conecta trace source de transmissão
        phy->TraceConnectWithoutContext("StartSending",
                                        MakeBoundCallback(&OnTxStart, i));
    }

    // ── Conecta callbacks do GW ───────────────────────────────────────────────
    for (uint32_t k = 0; k < gateways.GetN(); ++k)
    {
        auto gwNd  = DynamicCast<LoraNetDevice>(gateways.Get(k)->GetDevice(0));
        auto gwPhy = gwNd->GetPhy();

        gwPhy->TraceConnectWithoutContext("ReceivedPacket",
                                          MakeCallback(&OnGwRecv));
        gwPhy->TraceConnectWithoutContext("LostPacketBecauseInterference",
                                          MakeCallback(&OnCollision));
        gwPhy->TraceConnectWithoutContext("LostPacketBecauseNoMoreReceivers",
                                          MakeCallback(&OnNoReceivers));
        gwPhy->TraceConnectWithoutContext("LostPacketBecauseUnderSensitivity",
                                          MakeCallback(&OnUnderSensitivity));
    }

    // ── Modelo de energia — SX1272 / RN2483 (parametros.md) ──────────────────
    BasicEnergySourceHelper srcHelper;
    srcHelper.Set("BasicEnergySourceInitialEnergyJ", DoubleValue(10000.0)); // bateria virtual
    srcHelper.Set("BasicEnergySupplyVoltageV",       DoubleValue(3.3));
    EnergySourceContainer sources = srcHelper.Install(endDevices);

    LoraRadioEnergyModelHelper energyHelper;
    energyHelper.Set("StandbyCurrentA", DoubleValue(0.0014));     // 1.4 mA
    energyHelper.Set("SleepCurrentA",   DoubleValue(0.0000015));  // 0.0015 mA
    energyHelper.Set("RxCurrentA",      DoubleValue(0.0112));     // 11.2 mA
    energyHelper.SetTxCurrentModel("ns3::ConstantLoraTxCurrentModel",
                                   "TxCurrent", DoubleValue(0.038)); // 38 mA @ 14 dBm
    energyHelper.Install(edDevs, sources);

    // ── Aplicação: uplink periódico, payload 20 bytes ─────────────────────────
    PeriodicSenderHelper senderHelper;
    senderHelper.SetPeriod(Seconds(g_appPeriod));
    senderHelper.SetPacketSize(20);
    ApplicationContainer apps = senderHelper.Install(endDevices);
    apps.Start(Seconds(0));
    apps.Stop(Seconds(g_simTime));

    // ── Execução ──────────────────────────────────────────────────────────────
    Simulator::Stop(Seconds(g_simTime));
    std::cout << "[ns-3] Iniciando simulação (" << g_simTime << " s)...\n";
    Simulator::Run();

    // Energia deve ser lida ANTES de Simulator::Destroy() para evitar
    // que o relógio seja zerado e a duração fique negativa (NS_ASSERT).
    std::vector<double> energyJ(g_nDevices);
    for (int i = 0; i < g_nDevices; ++i)
    {
        auto src = DynamicCast<BasicEnergySource>(sources.Get(i));
        energyJ[i] = 10000.0 - src->GetRemainingEnergy();
    }

    Simulator::Destroy();
    std::cout << "[ns-3] Simulação concluída.\n\n";

    // ── Métricas ──────────────────────────────────────────────────────────────
    int totalSent = std::accumulate(g_sent.begin(), g_sent.end(), 0);
    int totalRecv = std::accumulate(g_recv.begin(), g_recv.end(), 0);
    double pdr    = (totalSent > 0) ? 100.0 * totalRecv / totalSent : 0.0;

    // Throughput útil: bits de payload entregues por segundo
    double tputBps = (totalRecv * 20.0 * 8.0) / g_simTime;

    // Taxa de colisão (interferência / total enviado)
    double collRate = (totalSent > 0) ? 100.0 * g_coll / totalSent : 0.0;

    // Totais de energia
    double totalEnergyJ = 0.0, minE = 1e18, maxE = 0.0;
    for (int i = 0; i < g_nDevices; ++i)
    {
        totalEnergyJ += energyJ[i];
        if (energyJ[i] < minE) minE = energyJ[i];
        if (energyJ[i] > maxE) maxE = energyJ[i];
    }

    // SNR analítico médio (média determinística, sem shadowing estocástico)
    double snrMean = 0.0;
    for (int i = 0; i < g_nDevices; ++i)
    {
        double d  = std::max(1.0, distToGw[i]);
        double pl = 7.7 + 10.0 * g_plExp * std::log10(d);
        snrMean  += (g_txPower - pl) - kNoiseFloorDbm;
    }
    snrMean /= g_nDevices;

    // Distribuição de SF
    int sfCnt[6] = {};
    for (int i = 0; i < g_nDevices; ++i)
        if (assignedSf[i] >= 7 && assignedSf[i] <= 12)
            sfCnt[assignedSf[i] - 7]++;

    // ── Saída: terminal ───────────────────────────────────────────────────────
    const int W = 30;
    auto line = [](){ std::cout << std::string(62, '=') << "\n"; };

    std::cout << std::fixed;
    line();
    std::cout << "   LORAWAN — BASELINE SEM OTIMIZACAO\n";
    line();

    std::cout << "\n CONFIGURACAO:\n";
    std::cout << "  " << std::left << std::setw(W) << "End Devices"
              << g_nDevices << "\n";
    std::cout << "  " << std::setw(W) << "Gateways" << g_nGateways << "\n";
    std::cout << "  " << std::setw(W) << "Area (disco raio)"
              << (int)g_radius << " m  (~10km x 10km)\n";
    std::cout << "  " << std::setw(W) << "Tempo de simulacao"
              << (int)g_simTime << " s (1 hora)\n";
    std::cout << "  " << std::setw(W) << "Periodo TX"
              << g_appPeriod << " s\n";
    std::cout << "  " << std::setw(W) << "Payload" << "20 bytes\n";
    std::cout << "  " << std::setw(W) << "Banda / CR"
              << "125 kHz / 4:5\n";
    std::cout << "  " << std::setw(W) << "Potencia TX"
              << g_txPower << " dBm (fixo)\n";
    std::cout << "  " << std::setw(W) << "Canal"
              << "log-normal shadowing\n";
    std::cout << "  " << std::setw(W) << "  n (expoente)"
              << g_plExp << "\n";
    std::cout << "  " << std::setw(W) << "  sigma shadowing"
              << g_shadowSigma << " dB\n";
    std::cout << "  " << std::setw(W) << "Piso de ruido (kTBF)"
              << kNoiseFloorDbm << " dBm\n";
    std::cout << "  " << std::setw(W) << "ADR" << "Desabilitado\n";
    std::cout << "  " << std::setw(W) << "Mobilidade"
              << (g_static ? "Estático (sem mobilidade)"
                           : "Random Walk (v=1.5 m/s, T=10 s)") << "\n";
    std::cout << "  " << std::setw(W) << "Seed" << g_seed << "\n";

    std::cout << "\n DISTRIBUICAO DE SF (por distancia ao GW):\n";
    const char* sfLabels[6] = {"SF7","SF8","SF9","SF10","SF11","SF12"};
    for (int s = 0; s < 6; ++s)
    {
        std::cout << "  " << std::left << std::setw(6) << sfLabels[s]
                  << "  " << std::setw(3) << sfCnt[s] << " devs  ("
                  << std::setprecision(1)
                  << 100.0 * sfCnt[s] / g_nDevices << " %)\n";
    }

    std::cout << "\n METRICAS DE DESEMPENHO:\n";
    std::cout << "  " << std::setw(W) << "Pacotes enviados" << totalSent << "\n";
    std::cout << "  " << std::setw(W) << "Pacotes recebidos" << totalRecv << "\n";
    std::cout << "  " << std::setw(W) << "Pacotes perdidos"
              << (totalSent - totalRecv) << "\n";
    std::cout << "    " << std::setw(W-2) << "-> Interferencia (colisao)"
              << g_coll << "\n";
    std::cout << "    " << std::setw(W-2) << "-> Sem demoduladores GW"
              << g_noRecv << "\n";
    std::cout << "    " << std::setw(W-2) << "-> Abaixo da sensibilidade"
              << g_underSens << "\n";
    std::cout << "  " << std::setw(W) << "PDR"
              << std::setprecision(2) << pdr << " %\n";
    std::cout << "  " << std::setw(W) << "Throughput util"
              << std::setprecision(2) << tputBps << " bps\n";
    std::cout << "  " << std::setw(W) << "Taxa de colisao"
              << std::setprecision(2) << collRate << " %\n";
    std::cout << "  " << std::setw(W) << "SNR medio (analitico)"
              << std::setprecision(2) << snrMean << " dB\n";

    std::cout << "\n CONSUMO DE ENERGIA:\n";
    std::cout << "  " << std::setw(W) << "Total (rede)"
              << std::setprecision(4) << totalEnergyJ << " J\n";
    std::cout << "  " << std::setw(W) << "Media por dispositivo"
              << totalEnergyJ / g_nDevices << " J\n";
    std::cout << "  " << std::setw(W) << "Minimo" << minE << " J\n";
    std::cout << "  " << std::setw(W) << "Maximo" << maxE << " J\n";
    line();

    // ── Salva CSV ─────────────────────────────────────────────────────────────
    std::ofstream csv(g_outFile);
    if (csv.is_open())
    {
        csv << std::fixed;
        csv << "# LoRaWAN Baseline - Sem Otimizacao\n";
        csv << "# seed=" << g_seed
            << " nDevices=" << g_nDevices
            << " simTime=" << g_simTime << "s"
            << " appPeriod=" << g_appPeriod << "s"
            << " plExp=" << g_plExp
            << " shadowSigma=" << g_shadowSigma << "dB\n";

        // Métricas globais
        csv << "\nmetric,value\n";
        csv << "pdr_pct," << std::setprecision(4) << pdr << "\n";
        csv << "packets_sent," << totalSent << "\n";
        csv << "packets_received," << totalRecv << "\n";
        csv << "packets_lost," << (totalSent - totalRecv) << "\n";
        csv << "lost_interference," << g_coll << "\n";
        csv << "lost_no_receivers," << g_noRecv << "\n";
        csv << "lost_under_sensitivity," << g_underSens << "\n";
        csv << "throughput_bps," << std::setprecision(4) << tputBps << "\n";
        csv << "collision_rate_pct," << std::setprecision(4) << collRate << "\n";
        csv << "snr_mean_db," << std::setprecision(4) << snrMean << "\n";
        csv << "total_energy_j," << std::setprecision(6) << totalEnergyJ << "\n";
        csv << "mean_energy_j," << totalEnergyJ / g_nDevices << "\n";
        csv << "min_energy_j," << minE << "\n";
        csv << "max_energy_j," << maxE << "\n";
        for (int s = 0; s < 6; ++s)
            csv << "sf" << (7 + s) << "_count," << sfCnt[s] << "\n";

        // Por dispositivo
        csv << "\ndev_id,sf,dist_to_gw_m,sent,received,pdr_pct,energy_j,snr_db\n";
        for (int i = 0; i < g_nDevices; ++i)
        {
            double devPdr = (g_sent[i] > 0)
                                ? 100.0 * g_recv[i] / g_sent[i]
                                : 0.0;
            double d  = std::max(1.0, distToGw[i]);
            double pl = 7.7 + 10.0 * g_plExp * std::log10(d);
            double snr = (g_txPower - pl) - kNoiseFloorDbm;

            csv << i << ","
                << static_cast<int>(assignedSf[i]) << ","
                << std::setprecision(1) << distToGw[i] << ","
                << g_sent[i] << ","
                << g_recv[i] << ","
                << std::setprecision(2) << devPdr << ","
                << std::setprecision(6) << energyJ[i] << ","
                << std::setprecision(2) << snr << "\n";
        }
        csv.close();
        std::cout << "\n CSV: " << g_outFile << "\n";
    }
    else
    {
        std::cerr << "[AVISO] Nao foi possivel salvar o CSV em results/\n";
    }

    return 0;
}
