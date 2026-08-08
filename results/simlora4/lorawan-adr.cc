/*
 * LoRaWAN — Com ADR Ativo
 *
 * Mesmos parâmetros de parametros.md (e de lorawan-no-opt.cc), mas com:
 *   - NetworkServer + AdrComponent habilitado
 *   - Forwarder em cada GW
 *   - ADR ajusta SF e TP de cada dispositivo ao longo da simulação
 *
 * Parâmetros idênticos ao baseline:
 *   50 EDs, 1 GW, disco raio 5000 m, seed=42, 3600 s
 *   Random Walk: v=1.5 m/s, T=10 s
 *   Log-normal shadowing: n=2.75, σ=8 dB
 *   Payload=20 B, BW=125 kHz, CR=4/5, TX inicial=14 dBm
 *   Energia: SX1272/RN2483, V=3.3 V
 *
 * Saída:
 *   — Resumo no terminal
 *   — results/lorawan-adr-results.csv
 */

#include "ns3/basic-energy-source-helper.h"
#include "ns3/basic-energy-source.h"
#include "ns3/boolean.h"
#include "ns3/class-a-end-device-lorawan-mac.h"
#include "ns3/command-line.h"
#include "ns3/double.h"
#include "ns3/end-device-lora-phy.h"
#include "ns3/end-device-lorawan-mac.h"
#include "ns3/forwarder-helper.h"
#include "ns3/gateway-lora-phy.h"
#include "ns3/gateway-lorawan-mac.h"
#include "ns3/lora-channel.h"
#include "ns3/lora-device-address-generator.h"
#include "ns3/lora-helper.h"
#include "ns3/lora-net-device.h"
#include "ns3/lora-phy-helper.h"
#include "ns3/lora-radio-energy-model-helper.h"
#include "ns3/lorawan-mac-helper.h"
#include "ns3/mobility-helper.h"
#include "ns3/mobility-model.h"
#include "ns3/network-server-helper.h"
#include "ns3/node-container.h"
#include "ns3/periodic-sender-helper.h"
#include "ns3/point-to-point-helper.h"
#include "ns3/pointer.h"
#include "ns3/propagation-delay-model.h"
#include "ns3/propagation-loss-model.h"
#include "ns3/random-variable-stream.h"
#include "ns3/rectangle.h"
#include "ns3/rng-seed-manager.h"
#include "ns3/simulator.h"
#include "ns3/string.h"
#include <string>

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

NS_LOG_COMPONENT_DEFINE("LorawanAdr");

// ── Parâmetros ────────────────────────────────────────────────────────────────
static int    g_nDevices    = 50;
static int    g_nGateways   = 1;
static double g_radius      = 5000.0;
static double g_simTime     = 3600.0;
static int    g_appPeriod   = 120;      // mesmo do baseline
static int    g_seed        = 42;
static double g_plExp       = 2.75;
static double g_shadowSigma = 8.0;
static double      g_txPower  = 14.0;     // dBm inicial (ADR pode reduzir)
static double      g_gwHeight = 30.0;
static double      g_edHeight = 1.5;
static std::string g_outFile  = "results/lorawan-adr-results.csv";
static bool        g_static   = false;
static const double kNoiseFloorDbm = -116.9;

// ── Contadores ────────────────────────────────────────────────────────────────
static std::vector<int>        g_sent;
static std::vector<int>        g_recv;
static std::map<uint64_t, int> g_uidToDev;
static std::set<uint64_t>      g_recvUids;
static int                     g_coll      = 0;
static int                     g_noRecv    = 0;
static int                     g_underSens = 0;
static std::set<uint64_t>      g_lostUids;

// ── Callbacks ─────────────────────────────────────────────────────────────────
static void
OnTxStart(int devIdx, Ptr<const Packet> pkt, uint32_t)
{
    g_sent[devIdx]++;
    g_uidToDev[pkt->GetUid()] = devIdx;
}

static void
OnGwRecv(Ptr<const Packet> pkt, uint32_t)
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
OnCollision(Ptr<const Packet> pkt, uint32_t)
{
    if (g_lostUids.insert(pkt->GetUid()).second)
        g_coll++;
}

static void
OnNoReceivers(Ptr<const Packet> pkt, uint32_t)
{
    if (g_lostUids.insert(pkt->GetUid()).second)
        g_noRecv++;
}

static void
OnUnderSensitivity(Ptr<const Packet> pkt, uint32_t)
{
    if (g_lostUids.insert(pkt->GetUid()).second)
        g_underSens++;
}

// ── Main ──────────────────────────────────────────────────────────────────────
int
main(int argc, char* argv[])
{
    CommandLine cmd(__FILE__);
    cmd.AddValue("nDevices",    "Nº de end devices",            g_nDevices);
    cmd.AddValue("radius",      "Raio do deployment (m)",       g_radius);
    cmd.AddValue("simTime",     "Duração da simulação (s)",     g_simTime);
    cmd.AddValue("appPeriod",   "Período de transmissão (s)",   g_appPeriod);
    cmd.AddValue("seed",        "Semente aleatória",            g_seed);
    cmd.AddValue("plExp",       "Expoente log-distance",        g_plExp);
    cmd.AddValue("shadowSigma", "Desvio do shadowing (dB)",     g_shadowSigma);
    cmd.AddValue("txPower",     "Potência TX inicial (dBm)",    g_txPower);
    cmd.AddValue("outFile",     "Arquivo de saída CSV",         g_outFile);
    cmd.AddValue("static",      "Nós estáticos (sem mobilidade)", g_static);
    cmd.Parse(argc, argv);

    RngSeedManager::SetSeed(g_seed);
    RngSeedManager::SetRun(g_seed);

    // ── Canal ─────────────────────────────────────────────────────────────────
    auto logDist = CreateObject<LogDistancePropagationLossModel>();
    logDist->SetPathLossExponent(g_plExp);
    logDist->SetReference(1.0, 7.7);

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
    // EU868 para o NetworkServer (não ALOHA) — necessário para ADR
    macHelper.SetRegion(LorawanMacHelper::EU);

    LoraHelper loraHelper;
    loraHelper.EnablePacketTracking();

    // ── End Devices ───────────────────────────────────────────────────────────
    NodeContainer endDevices;
    endDevices.Create(g_nDevices);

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
        mobED.SetMobilityModel(
            "ns3::RandomWalk2dMobilityModel",
            "Mode",   StringValue("Time"),
            "Time",   StringValue("10s"),
            "Speed",  StringValue("ns3::ConstantRandomVariable[Constant=1.5]"),
            "Bounds", RectangleValue(Rectangle(-g_radius, g_radius,
                                               -g_radius, g_radius)));
    }
    mobED.Install(endDevices);

    for (auto it = endDevices.Begin(); it != endDevices.End(); ++it)
    {
        auto mob = (*it)->GetObject<MobilityModel>();
        Vector pos = mob->GetPosition();
        pos.z = g_edHeight;
        mob->SetPosition(pos);
    }

    // Gerador de endereços necessário para o NetworkServer identificar EDs
    Ptr<LoraDeviceAddressGenerator> addrGen =
        CreateObject<LoraDeviceAddressGenerator>(54, 1864);
    macHelper.SetAddressGenerator(addrGen);

    phyHelper.SetDeviceType(LoraPhyHelper::ED);
    macHelper.SetDeviceType(LorawanMacHelper::ED_A);
    NetDeviceContainer edDevs = loraHelper.Install(phyHelper, macHelper, endDevices);

    // ── Gateway ───────────────────────────────────────────────────────────────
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

    // ── SF inicial por distância (ADR parte daqui e ajusta ao longo do tempo)
    LorawanMacHelper::SetSpreadingFactorsUp(endDevices, gateways, channel);

    // ── Energia (lida ANTES de Destroy()) ────────────────────────────────────
    BasicEnergySourceHelper srcHelper;
    srcHelper.Set("BasicEnergySourceInitialEnergyJ", DoubleValue(10000.0));
    srcHelper.Set("BasicEnergySupplyVoltageV",       DoubleValue(3.3));
    EnergySourceContainer sources = srcHelper.Install(endDevices);

    LoraRadioEnergyModelHelper energyHelper;
    energyHelper.Set("StandbyCurrentA", DoubleValue(0.0014));
    energyHelper.Set("SleepCurrentA",   DoubleValue(0.0000015));
    energyHelper.Set("RxCurrentA",      DoubleValue(0.0112));
    energyHelper.SetTxCurrentModel("ns3::ConstantLoraTxCurrentModel",
                                   "TxCurrent", DoubleValue(0.038));
    energyHelper.Install(edDevs, sources);

    // ── Inicializa contadores e conecta callbacks ──────────────────────────────
    g_sent.assign(g_nDevices, 0);
    g_recv.assign(g_nDevices, 0);

    std::vector<double> distToGw(g_nDevices);
    std::vector<uint8_t> sfInit(g_nDevices);
    Vector gwPos = gateways.Get(0)->GetObject<MobilityModel>()->GetPosition();

    for (int i = 0; i < g_nDevices; ++i)
    {
        auto nd  = DynamicCast<LoraNetDevice>(endDevices.Get(i)->GetDevice(0));
        auto phy = DynamicCast<EndDeviceLoraPhy>(nd->GetPhy());
        auto mac = DynamicCast<ClassAEndDeviceLorawanMac>(nd->GetMac());

        sfInit[i] = mac->GetSfFromDataRate(mac->GetDataRate());

        Vector edPos = endDevices.Get(i)->GetObject<MobilityModel>()->GetPosition();
        double dx = edPos.x - gwPos.x;
        double dy = edPos.y - gwPos.y;
        distToGw[i] = std::sqrt(dx * dx + dy * dy);

        phy->TraceConnectWithoutContext("StartSending",
                                        MakeBoundCallback(&OnTxStart, i));
    }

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

    // ── Aplicação ─────────────────────────────────────────────────────────────
    PeriodicSenderHelper senderHelper;
    senderHelper.SetPeriod(Seconds(g_appPeriod));
    senderHelper.SetPacketSize(20);
    ApplicationContainer apps = senderHelper.Install(endDevices);
    apps.Start(Seconds(0));
    apps.Stop(Seconds(g_simTime));

    // ── NetworkServer com ADR ─────────────────────────────────────────────────
    Ptr<Node> nsNode = CreateObject<Node>();

    PointToPointHelper p2p;
    p2p.SetDeviceAttribute("DataRate", StringValue("5Mbps"));
    p2p.SetChannelAttribute("Delay",   StringValue("2ms"));

    P2PGwRegistration_t gwReg;
    for (auto gw = gateways.Begin(); gw != gateways.End(); ++gw)
    {
        auto container = p2p.Install(nsNode, *gw);
        auto dev = DynamicCast<PointToPointNetDevice>(container.Get(0));
        gwReg.emplace_back(dev, *gw);
    }

    NetworkServerHelper nsHelper;
    nsHelper.SetGatewaysP2P(gwReg);
    nsHelper.SetEndDevices(endDevices);
    nsHelper.EnableAdr(true);
    nsHelper.SetAdr("ns3::AdrComponent");
    nsHelper.Install(nsNode);

    ForwarderHelper forHelper;
    forHelper.Install(gateways);

    // ── Execução ──────────────────────────────────────────────────────────────
    Simulator::Stop(Seconds(g_simTime));
    std::cout << "[ns-3] Iniciando simulação COM ADR (" << g_simTime << " s)...\n";
    Simulator::Run();

    // Lê SF final e energia ANTES de Destroy()
    std::vector<uint8_t> sfFinal(g_nDevices);
    std::vector<double>  energyJ(g_nDevices);
    for (int i = 0; i < g_nDevices; ++i)
    {
        auto nd  = DynamicCast<LoraNetDevice>(endDevices.Get(i)->GetDevice(0));
        auto mac = DynamicCast<ClassAEndDeviceLorawanMac>(nd->GetMac());
        sfFinal[i] = mac->GetSfFromDataRate(mac->GetDataRate());

        auto src = DynamicCast<BasicEnergySource>(sources.Get(i));
        energyJ[i] = 10000.0 - src->GetRemainingEnergy();
    }

    Simulator::Destroy();
    std::cout << "[ns-3] Simulação concluída.\n\n";

    // ── Métricas ──────────────────────────────────────────────────────────────
    int totalSent = std::accumulate(g_sent.begin(), g_sent.end(), 0);
    int totalRecv = std::accumulate(g_recv.begin(), g_recv.end(), 0);
    double pdr    = (totalSent > 0) ? 100.0 * totalRecv / totalSent : 0.0;
    double tputBps = (totalRecv * 20.0 * 8.0) / g_simTime;
    double collRate = (totalSent > 0) ? 100.0 * g_coll / totalSent : 0.0;

    double totalEnergyJ = 0.0, minE = 1e18, maxE = 0.0;
    for (int i = 0; i < g_nDevices; ++i)
    {
        totalEnergyJ += energyJ[i];
        if (energyJ[i] < minE) minE = energyJ[i];
        if (energyJ[i] > maxE) maxE = energyJ[i];
    }

    double snrMean = 0.0;
    for (int i = 0; i < g_nDevices; ++i)
    {
        double d  = std::max(1.0, distToGw[i]);
        double pl = 7.7 + 10.0 * g_plExp * std::log10(d);
        snrMean  += (g_txPower - pl) - kNoiseFloorDbm;
    }
    snrMean /= g_nDevices;

    // Distribuição de SF (inicial e final)
    int sfInitCnt[6] = {}, sfFinalCnt[6] = {};
    for (int i = 0; i < g_nDevices; ++i)
    {
        if (sfInit[i]  >= 7 && sfInit[i]  <= 12) sfInitCnt[sfInit[i]  - 7]++;
        if (sfFinal[i] >= 7 && sfFinal[i] <= 12) sfFinalCnt[sfFinal[i] - 7]++;
    }

    // ── Terminal ──────────────────────────────────────────────────────────────
    const int W = 30;
    auto line = [](){ std::cout << std::string(62, '=') << "\n"; };
    std::cout << std::fixed;
    line();
    std::cout << "   LORAWAN — COM ADR ATIVO (AdrComponent)\n";
    line();

    std::cout << "\n CONFIGURACAO:\n";
    std::cout << "  " << std::left << std::setw(W) << "End Devices" << g_nDevices << "\n";
    std::cout << "  " << std::setw(W) << "Gateways" << g_nGateways << "\n";
    std::cout << "  " << std::setw(W) << "Area (disco raio)"
              << (int)g_radius << " m  (~10km x 10km)\n";
    std::cout << "  " << std::setw(W) << "Tempo de simulacao"
              << (int)g_simTime << " s (1 hora)\n";
    std::cout << "  " << std::setw(W) << "Periodo TX" << g_appPeriod << " s\n";
    std::cout << "  " << std::setw(W) << "Payload" << "20 bytes\n";
    std::cout << "  " << std::setw(W) << "Banda / CR" << "125 kHz / 4:5\n";
    std::cout << "  " << std::setw(W) << "Potencia TX inicial"
              << g_txPower << " dBm\n";
    std::cout << "  " << std::setw(W) << "Canal" << "log-normal shadowing\n";
    std::cout << "  " << std::setw(W) << "  n (expoente)" << g_plExp << "\n";
    std::cout << "  " << std::setw(W) << "  sigma shadowing"
              << g_shadowSigma << " dB\n";
    std::cout << "  " << std::setw(W) << "ADR" << "Habilitado (AdrComponent)\n";
    std::cout << "  " << std::setw(W) << "Mobilidade"
              << (g_static ? "Estático (sem mobilidade)"
                           : "Random Walk (v=1.5 m/s, T=10 s)") << "\n";
    std::cout << "  " << std::setw(W) << "Seed" << g_seed << "\n";

    const char* sfLabels[6] = {"SF7","SF8","SF9","SF10","SF11","SF12"};
    std::cout << "\n DISTRIBUICAO DE SF:\n";
    std::cout << "  " << std::left << std::setw(8) << "SF"
              << std::setw(14) << "  Inicial" << "  Final\n";
    for (int s = 0; s < 6; ++s)
    {
        std::cout << "  " << std::setw(8) << sfLabels[s]
                  << std::setw(4) << sfInitCnt[s] << " devs  ("
                  << std::setprecision(1)
                  << std::setw(5) << 100.0 * sfInitCnt[s] / g_nDevices << " %)  →  "
                  << sfFinalCnt[s] << " devs  ("
                  << std::setw(5) << 100.0 * sfFinalCnt[s] / g_nDevices << " %)\n";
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
              << tputBps << " bps\n";
    std::cout << "  " << std::setw(W) << "Taxa de colisao"
              << collRate << " %\n";
    std::cout << "  " << std::setw(W) << "SNR medio (analitico)"
              << snrMean << " dB\n";

    std::cout << "\n CONSUMO DE ENERGIA:\n";
    std::cout << "  " << std::setw(W) << "Total (rede)"
              << std::setprecision(4) << totalEnergyJ << " J\n";
    std::cout << "  " << std::setw(W) << "Media por dispositivo"
              << totalEnergyJ / g_nDevices << " J\n";
    std::cout << "  " << std::setw(W) << "Minimo" << minE << " J\n";
    std::cout << "  " << std::setw(W) << "Maximo" << maxE << " J\n";
    line();

    // ── CSV ───────────────────────────────────────────────────────────────────
    std::ofstream csv(g_outFile);
    if (csv.is_open())
    {
        csv << std::fixed;
        csv << "# LoRaWAN Com ADR Ativo\n";
        csv << "# seed=" << g_seed
            << " nDevices=" << g_nDevices
            << " simTime=" << g_simTime << "s"
            << " appPeriod=" << g_appPeriod << "s\n";

        csv << "\nmetric,value\n";
        csv << "pdr_pct," << std::setprecision(4) << pdr << "\n";
        csv << "packets_sent," << totalSent << "\n";
        csv << "packets_received," << totalRecv << "\n";
        csv << "packets_lost," << (totalSent - totalRecv) << "\n";
        csv << "lost_interference," << g_coll << "\n";
        csv << "lost_no_receivers," << g_noRecv << "\n";
        csv << "lost_under_sensitivity," << g_underSens << "\n";
        csv << "throughput_bps," << std::setprecision(4) << tputBps << "\n";
        csv << "collision_rate_pct," << collRate << "\n";
        csv << "snr_mean_db," << snrMean << "\n";
        csv << "total_energy_j," << std::setprecision(6) << totalEnergyJ << "\n";
        csv << "mean_energy_j," << totalEnergyJ / g_nDevices << "\n";
        csv << "min_energy_j," << minE << "\n";
        csv << "max_energy_j," << maxE << "\n";
        for (int s = 0; s < 6; ++s)
        {
            csv << "sf" << (7 + s) << "_init_count,"  << sfInitCnt[s]  << "\n";
            csv << "sf" << (7 + s) << "_final_count," << sfFinalCnt[s] << "\n";
        }

        csv << "\ndev_id,sf_init,sf_final,dist_to_gw_m,sent,received,pdr_pct,energy_j,snr_db\n";
        for (int i = 0; i < g_nDevices; ++i)
        {
            double devPdr = (g_sent[i] > 0)
                                ? 100.0 * g_recv[i] / g_sent[i]
                                : 0.0;
            double d  = std::max(1.0, distToGw[i]);
            double pl = 7.7 + 10.0 * g_plExp * std::log10(d);
            double snr = (g_txPower - pl) - kNoiseFloorDbm;

            csv << i << ","
                << static_cast<int>(sfInit[i])  << ","
                << static_cast<int>(sfFinal[i]) << ","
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

    return 0;
}
