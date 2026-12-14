#include "PorceTelemetryComponent.h"

#include "PorceGroundFrustum.h"
#include "PorceSemanticProxyActor.h"
#include "PorceSemanticProxyInstancedBatchActor.h"

#include "GenericPlatform/GenericPlatformFile.h"
#include "HAL/PlatformFileManager.h"
#include "Misc/DateTime.h"
#include "Misc/Paths.h"

#include "Components/SceneComponent.h"
#include "Components/StaticMeshComponent.h"
#include "Components/TextRenderComponent.h"
#include "Engine/StaticMesh.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Engine/World.h"
#include "Engine/Engine.h"
#include "Engine/GameViewportClient.h"
#include "GameFramework/Actor.h"
#include "Dom/JsonObject.h"
#include "HAL/PlatformMisc.h"
#include "HttpModule.h"
#include "HttpManager.h"
#include "Interfaces/IHttpRequest.h"
#include "Interfaces/IHttpResponse.h"
#include "Serialization/JsonSerializer.h"
#include "Serialization/JsonWriter.h"
#include "UObject/UObjectGlobals.h"
#include "Widgets/Input/SButton.h"
#include "Widgets/Layout/SBorder.h"
#include "Widgets/SWeakWidget.h"
#include "Widgets/Text/STextBlock.h"
#include "CesiumGlobeAnchorComponent.h"

#ifdef GetEnvironmentVariable
#undef GetEnvironmentVariable
#endif

DEFINE_LOG_CATEGORY_STATIC(LogPorceTelemetry, Log, All);

namespace
{
bool ParseEnvBool(const TCHAR* Key)
{
    const FString RawValue = FPlatformMisc::GetEnvironmentVariable(Key).TrimStartAndEnd();
    if (RawValue.IsEmpty())
    {
        return false;
    }
    const FString Normalized = RawValue.ToLower();
    return (
        Normalized == TEXT("1")
        || Normalized == TEXT("true")
        || Normalized == TEXT("yes")
        || Normalized == TEXT("on")
    );
}

bool IsSemanticProxyBackendName(const FString& RawValue)
{
    const FString Normalized = RawValue.TrimStartAndEnd().ToLower();
    return (
        Normalized == TEXT("sppa")
        || Normalized == TEXT("semantic_proxy")
        || Normalized == TEXT("semantic-proxy")
        || Normalized == TEXT("proxy")
        || Normalized == TEXT("generated")
    );
}

bool IsSemanticProxyInstancedBackendName(const FString& RawValue)
{
    const FString Normalized = RawValue.TrimStartAndEnd().ToLower();
    return (
        Normalized == TEXT("sppa_hism")
        || Normalized == TEXT("sppa-hism")
        || Normalized == TEXT("semantic_proxy_instanced")
        || Normalized == TEXT("semantic-proxy-instanced")
        || Normalized == TEXT("semantic_proxy_hism")
        || Normalized == TEXT("instanced")
        || Normalized == TEXT("hism")
    );
}

const TCHAR* SpawnBackendName(EPorceTwinSpawnBackend Backend)
{
    switch (Backend)
    {
    case EPorceTwinSpawnBackend::SemanticProxy:
        return TEXT("SemanticProxy");
    case EPorceTwinSpawnBackend::SemanticProxyInstanced:
        return TEXT("SemanticProxyInstanced");
    case EPorceTwinSpawnBackend::UnrealAssets:
    default:
        return TEXT("UnrealAssets");
    }
}

const TCHAR* SpawnBackendShortName(EPorceTwinSpawnBackend Backend)
{
    switch (Backend)
    {
    case EPorceTwinSpawnBackend::SemanticProxy:
        return TEXT("sppa");
    case EPorceTwinSpawnBackend::SemanticProxyInstanced:
        return TEXT("sppa_hism");
    case EPorceTwinSpawnBackend::UnrealAssets:
    default:
        return TEXT("assets");
    }
}

float Clamp01(float Value)
{
    return FMath::Max(0.0f, FMath::Min(1.0f, Value));
}

bool TryGetYawDeg(const TSharedPtr<FJsonObject>& Obj, float& OutYawDeg)
{
    if (!Obj.IsValid())
    {
        return false;
    }

    double YawCandidate = 0.0;
    if (
        Obj->TryGetNumberField(TEXT("yaw_deg"), YawCandidate)
        || Obj->TryGetNumberField(TEXT("heading_deg"), YawCandidate)
        || Obj->TryGetNumberField(TEXT("azimuth_deg"), YawCandidate)
    )
    {
        if (FMath::IsFinite(YawCandidate))
        {
            OutYawDeg = static_cast<float>(YawCandidate);
            return true;
        }
    }

    if (
        Obj->TryGetNumberField(TEXT("yaw_rad"), YawCandidate)
        || Obj->TryGetNumberField(TEXT("heading_rad"), YawCandidate)
    )
    {
        if (FMath::IsFinite(YawCandidate))
        {
            OutYawDeg = static_cast<float>(FMath::RadiansToDegrees(YawCandidate));
            return true;
        }
    }

    return false;
}

bool TrySerializeJsonObject(const TSharedPtr<FJsonObject>& Obj, FString& OutJson)
{
    if (!Obj.IsValid())
    {
        return false;
    }
    OutJson.Reset();
    TSharedRef<TJsonWriter<>> Writer = TJsonWriterFactory<>::Create(&OutJson);
    return FJsonSerializer::Serialize(Obj.ToSharedRef(), Writer) && !OutJson.IsEmpty();
}

bool TryExtractJsonPayload(
    const TSharedPtr<FJsonObject>& Obj,
    const TCHAR* ObjectField,
    const TCHAR* StringField,
    FString& OutJson
)
{
    OutJson.Reset();
    if (!Obj.IsValid())
    {
        return false;
    }

    const TSharedPtr<FJsonObject>* PayloadObj = nullptr;
    if (Obj->TryGetObjectField(ObjectField, PayloadObj) && PayloadObj != nullptr && PayloadObj->IsValid())
    {
        return TrySerializeJsonObject(*PayloadObj, OutJson);
    }

    FString PayloadString;
    if (Obj->TryGetStringField(StringField, PayloadString))
    {
        PayloadString = PayloadString.TrimStartAndEnd();
        if (!PayloadString.IsEmpty())
        {
            OutJson = PayloadString;
            return true;
        }
    }

    return false;
}

void TryLoadConfiguredActorClass(TSubclassOf<AActor>& Slot, const TCHAR* EnvKey, const TCHAR* Label)
{
    if (Slot != nullptr)
    {
        return;
    }

    const FString ClassPath = FPlatformMisc::GetEnvironmentVariable(EnvKey).TrimStartAndEnd();
    if (ClassPath.IsEmpty())
    {
        return;
    }

    UClass* LoadedClass = StaticLoadClass(AActor::StaticClass(), nullptr, *ClassPath);
    if (LoadedClass != nullptr)
    {
        Slot = LoadedClass;
        UE_LOG(LogPorceTelemetry, Log, TEXT("PORCE Twin V2 configured class loaded: %s -> %s"), Label, *ClassPath);
    }
    else
    {
        UE_LOG(LogPorceTelemetry, Warning, TEXT("PORCE Twin V2 configured class not found: %s (%s)"), Label, *ClassPath);
    }
}

UCesiumGlobeAnchorComponent* FindOrCreateGlobeAnchor(AActor* Actor)
{
    if (!IsValid(Actor))
    {
        return nullptr;
    }

    if (UCesiumGlobeAnchorComponent* Existing = Actor->FindComponentByClass<UCesiumGlobeAnchorComponent>())
    {
        return Existing;
    }

    const FName ComponentName = MakeUniqueObjectName(
        Actor,
        UCesiumGlobeAnchorComponent::StaticClass(),
        TEXT("PORCE_TwinAnchor")
    );

    UCesiumGlobeAnchorComponent* Created = NewObject<UCesiumGlobeAnchorComponent>(
        Actor,
        UCesiumGlobeAnchorComponent::StaticClass(),
        ComponentName
    );
    if (!IsValid(Created))
    {
        return nullptr;
    }

    Actor->AddInstanceComponent(Created);
    Created->RegisterComponent();
    Created->SetTeleportWhenUpdatingTransform(true);
    return Created;
}
}

UPorceTelemetryComponent::UPorceTelemetryComponent()
{
    PrimaryComponentTick.bCanEverTick = true;
    PrimaryComponentTick.bStartWithTickEnabled = true;
    // Only read when bGroundFrustum is enabled (values from run_matched_degradation_benchmark.py:277-279).
    ArchetypeHeightM.Add(TEXT("mv_distribution_pole"), 10.5);
    ArchetypeHeightM.Add(TEXT("hv_lattice_tower"), 26.0);
}

void UPorceTelemetryComponent::BeginPlay()
{
    Super::BeginPlay();
    LastPollTs = FPlatformTime::Seconds();

    if (bEnabled && !IsTwinConsumerEnabled())
    {
        UE_LOG(
            LogPorceTelemetry,
            Warning,
            TEXT("PORCE Twin V2 consumer disabled (set PORCE_UNREAL_TWIN_ENABLE=1 to enable).")
        );
    }

    if (EndpointUrl.TrimStartAndEnd().IsEmpty())
    {
        EndpointUrl = FPlatformMisc::GetEnvironmentVariable(TEXT("PORCE_UNREAL_TWIN_URL"));
        if (EndpointUrl.TrimStartAndEnd().IsEmpty())
        {
            EndpointUrl = FPlatformMisc::GetEnvironmentVariable(TEXT("PORCE_UNREAL_TELEMETRY_URL"));
        }
    }

    const FString EndpointNormalized = EndpointUrl.TrimStartAndEnd().ToLower();
    if (EndpointNormalized.Contains(TEXT("/api/unreal/telemetry")))
    {
        EndpointUrl = TEXT("http://127.0.0.1:8080/api/ui/data");
        UE_LOG(
            LogPorceTelemetry,
            Warning,
            TEXT("PORCE Twin V2 migrated legacy endpoint to %s"),
            *EndpointUrl
        );
    }

    if (PollRateHz <= 0.0f)
    {
        PollRateHz = 5.0f;
    }

    TryLoadConfiguredActorClass(DefaultObstacleActorClass, TEXT("PORCE_UNREAL_TWIN_DEFAULT_ACTOR_CLASS"), TEXT("default"));
    TryLoadConfiguredActorClass(TowerActorClass, TEXT("PORCE_UNREAL_TWIN_TOWER_ACTOR_CLASS"), TEXT("tower"));
    TryLoadConfiguredActorClass(CowActorClass, TEXT("PORCE_UNREAL_TWIN_COW_ACTOR_CLASS"), TEXT("cow"));
    TryLoadConfiguredActorClass(BikerActorClass, TEXT("PORCE_UNREAL_TWIN_BIKER_ACTOR_CLASS"), TEXT("biker"));
    TryLoadConfiguredActorClass(SemanticProxyActorClass, TEXT("PORCE_UNREAL_TWIN_SPPA_ACTOR_CLASS"), TEXT("sppa"));
    if (SemanticProxyInstancedBatchActorClass == nullptr)
    {
        TSubclassOf<AActor> ConfiguredInstancedClass;
        TryLoadConfiguredActorClass(ConfiguredInstancedClass, TEXT("PORCE_UNREAL_TWIN_SPPA_HISM_ACTOR_CLASS"), TEXT("sppa_hism"));
        if (ConfiguredInstancedClass != nullptr && ConfiguredInstancedClass.Get()->IsChildOf(APorceSemanticProxyInstancedBatchActor::StaticClass()))
        {
            SemanticProxyInstancedBatchActorClass = ConfiguredInstancedClass;
        }
    }

    if (SemanticProxyActorClass == nullptr)
    {
        SemanticProxyActorClass = APorceSemanticProxyActor::StaticClass();
    }
    if (SemanticProxyInstancedBatchActorClass == nullptr)
    {
        SemanticProxyInstancedBatchActorClass = APorceSemanticProxyInstancedBatchActor::StaticClass();
    }

    ApplyConfiguredSpawnBackendFromEnvironment();
    InstallSpawnBackendSwitchUI();
    OpenEpistemicCsv();
}

void UPorceTelemetryComponent::EndPlay(const EEndPlayReason::Type EndPlayReason)
{
    CloseEpistemicCsv();
    RemoveSpawnBackendSwitchUI();
    DestroyAllSpawnedActors();
    DestroyInstancedBatchActor();
    EntityStates.Empty();
    bRequestInFlight = false;
    Super::EndPlay(EndPlayReason);
}

void UPorceTelemetryComponent::TickComponent(float DeltaTime, ELevelTick TickType, FActorComponentTickFunction* ThisTickFunction)
{
    Super::TickComponent(DeltaTime, TickType, ThisTickFunction);
    if (!bEnabled || !IsTwinConsumerEnabled())
    {
        return;
    }

    const double NowTs = FPlatformTime::Seconds();
    const double PollPeriodS = ResolvePollPeriodS();
    if (!bRequestInFlight && (PollPeriodS <= 0.0 || (NowTs - LastPollTs) >= PollPeriodS))
    {
        StartPollRequest(NowTs);
    }
    PruneStaleEntities(NowTs);
    if (SpawnBackend == EPorceTwinSpawnBackend::SemanticProxyInstanced)
    {
        ApplyInstancedBatchFromStates();
    }
    WriteEpistemicCsv(NowTs);
}

void UPorceTelemetryComponent::PollNow()
{
    if (!bEnabled || !IsTwinConsumerEnabled())
    {
        return;
    }

    StartPollRequest(FPlatformTime::Seconds());
}

void UPorceTelemetryComponent::SendNow()
{
    PollNow();
}

bool UPorceTelemetryComponent::PollNowBlockingForTest(float TimeoutS)
{
    if (!bEnabled || !IsTwinConsumerEnabled() || bRequestInFlight)
    {
        return false;
    }

    bLastPollSucceededForTest = false;

    const double StartTs = FPlatformTime::Seconds();
    StartPollRequest(StartTs);
    if (!bRequestInFlight)
    {
        return bLastPollSucceededForTest;
    }

    FHttpManager& HttpManager = FHttpModule::Get().GetHttpManager();
    const double DeadlineTs = StartTs + FMath::Max(0.01, static_cast<double>(TimeoutS));
    double LastTickTs = StartTs;
    while (bRequestInFlight && FPlatformTime::Seconds() < DeadlineTs)
    {
        const double NowTs = FPlatformTime::Seconds();
        const float DeltaSeconds = static_cast<float>(FMath::Max(0.0, NowTs - LastTickTs));
        LastTickTs = NowTs;
        HttpManager.Tick(DeltaSeconds);
        FPlatformProcess::Sleep(0.001f);
    }

    if (bRequestInFlight)
    {
        UE_LOG(LogPorceTelemetry, Warning, TEXT("PORCE Twin V2 blocking test poll timed out after %.3f s."), TimeoutS);
        return false;
    }

    return bLastPollSucceededForTest;
}

bool UPorceTelemetryComponent::ApplyObstacleBatchJson(const FString& PayloadJson)
{
    const FString TrimmedPayload = PayloadJson.TrimStartAndEnd();
    if (TrimmedPayload.IsEmpty())
    {
        return false;
    }

    {
        TSharedPtr<FJsonObject> Root = MakeShared<FJsonObject>();
        TSharedRef<TJsonReader<>> Reader = TJsonReaderFactory<>::Create(TrimmedPayload);
        if (FJsonSerializer::Deserialize(Reader, Root) && Root.IsValid())
        {
            ParseUavPose(Root);
            const TArray<TSharedPtr<FJsonValue>>* Obstacles = nullptr;
            if (Root->TryGetArrayField(TEXT("obstacles"), Obstacles) && Obstacles != nullptr)
            {
                ApplyObstacleBatch(*Obstacles, FPlatformTime::Seconds(), 0.0);
                return true;
            }
        }
    }

    TArray<TSharedPtr<FJsonValue>> Obstacles;
    TSharedRef<TJsonReader<>> ArrayReader = TJsonReaderFactory<>::Create(TrimmedPayload);
    if (FJsonSerializer::Deserialize(ArrayReader, Obstacles))
    {
        ApplyObstacleBatch(Obstacles, FPlatformTime::Seconds(), 0.0);
        return true;
    }

    return false;
}

FString UPorceTelemetryComponent::GetFreshnessStateJsonForTest() const
{
    TArray<TSharedPtr<FJsonValue>> EntityValues;
    EntityValues.Reserve(EntityStates.Num());
    for (const TPair<FString, FPorceTwinEntityState>& Pair : EntityStates)
    {
        const FPorceTwinEntityState& State = Pair.Value;
        TSharedPtr<FJsonObject> Item = MakeShared<FJsonObject>();
        Item->SetStringField(TEXT("entity_id"), State.EntityId);
        Item->SetStringField(TEXT("class_name"), State.ClassName);
        Item->SetStringField(TEXT("source"), State.Source);
        Item->SetStringField(TEXT("source_session_id"), State.SourceSessionId);
        Item->SetStringField(TEXT("clock_domain"), State.ClockDomain);
        Item->SetStringField(TEXT("information_role"), State.InformationRole);
        Item->SetStringField(TEXT("freshness_reason"), State.FreshnessReason);
        Item->SetBoolField(TEXT("freshness_known"), State.bFreshnessKnown);
        Item->SetBoolField(TEXT("stale"), State.bStale);
        Item->SetNumberField(TEXT("confidence"), State.LastConfidence);
        Item->SetBoolField(TEXT("has_measurement_age_s"), State.bHasMeasurementAgeS);
        if (State.bHasMeasurementAgeS)
        {
            Item->SetNumberField(TEXT("measurement_age_s"), State.LastMeasurementAgeS);
        }
        Item->SetBoolField(TEXT("range_clamped"), State.bRangeClamped);
        Item->SetBoolField(TEXT("has_source_timestamp_s"), State.bHasSourceTimestampS);
        if (State.bHasSourceTimestampS)
        {
            Item->SetNumberField(TEXT("source_timestamp_s"), State.LastSourceTimestampS);
        }
        Item->SetBoolField(TEXT("has_source_sequence"), State.bHasSourceSequence);
        if (State.bHasSourceSequence)
        {
            Item->SetNumberField(TEXT("source_sequence"), static_cast<double>(State.LastSourceSequence));
        }
        Item->SetNumberField(TEXT("last_seen_monotonic_s"), State.LastSeenTs);
        Item->SetNumberField(TEXT("world_x_cm"), State.SmoothedWorldLocation.X);
        Item->SetNumberField(TEXT("world_y_cm"), State.SmoothedWorldLocation.Y);
        Item->SetNumberField(TEXT("world_z_cm"), State.SmoothedWorldLocation.Z);
        EntityValues.Add(MakeShared<FJsonValueObject>(Item));
    }

    TSharedPtr<FJsonObject> Root = MakeShared<FJsonObject>();
    Root->SetArrayField(TEXT("entities"), EntityValues);
    FString Output;
    TSharedRef<TJsonWriter<>> Writer = TJsonWriterFactory<>::Create(&Output);
    FJsonSerializer::Serialize(Root.ToSharedRef(), Writer);
    return Output;
}

void UPorceTelemetryComponent::SetSpawnBackend(EPorceTwinSpawnBackend NewBackend)
{
    if (SpawnBackend == NewBackend)
    {
        return;
    }

    SpawnBackend = NewBackend;
    UE_LOG(
        LogPorceTelemetry,
        Log,
        TEXT("PORCE Twin V2 spawn backend switched to %s"),
        SpawnBackendName(SpawnBackend)
    );
    RebuildSpawnedActorsForCurrentBackend();
}

void UPorceTelemetryComponent::ToggleSpawnBackend()
{
    if (SpawnBackend == EPorceTwinSpawnBackend::UnrealAssets)
    {
        SetSpawnBackend(EPorceTwinSpawnBackend::SemanticProxy);
    }
    else if (SpawnBackend == EPorceTwinSpawnBackend::SemanticProxy)
    {
        SetSpawnBackend(EPorceTwinSpawnBackend::SemanticProxyInstanced);
    }
    else
    {
        SetSpawnBackend(EPorceTwinSpawnBackend::UnrealAssets);
    }
}

EPorceTwinSpawnBackend UPorceTelemetryComponent::GetSpawnBackend() const
{
    return SpawnBackend;
}

bool UPorceTelemetryComponent::IsUsingSemanticProxyBackend() const
{
    return SpawnBackend == EPorceTwinSpawnBackend::SemanticProxy || SpawnBackend == EPorceTwinSpawnBackend::SemanticProxyInstanced;
}

bool UPorceTelemetryComponent::IsUsingInstancedSemanticProxyBackend() const
{
    return SpawnBackend == EPorceTwinSpawnBackend::SemanticProxyInstanced;
}

bool UPorceTelemetryComponent::IsTwinConsumerEnabled() const
{
    const FString TwinRaw = FPlatformMisc::GetEnvironmentVariable(TEXT("PORCE_UNREAL_TWIN_ENABLE")).TrimStartAndEnd();
    if (!TwinRaw.IsEmpty())
    {
        return ParseEnvBool(TEXT("PORCE_UNREAL_TWIN_ENABLE"));
    }

    const FString LegacyRaw = FPlatformMisc::GetEnvironmentVariable(TEXT("PORCE_UNREAL_TELEMETRY_ENABLE")).TrimStartAndEnd();
    if (!LegacyRaw.IsEmpty())
    {
        return ParseEnvBool(TEXT("PORCE_UNREAL_TELEMETRY_ENABLE"));
    }

    // Backward-compatible default: when no env flag is defined, honor component-level enable switch.
    return true;
}

double UPorceTelemetryComponent::ResolvePollPeriodS() const
{
    const double Hz = FMath::Max(0.0, static_cast<double>(PollRateHz));
    if (Hz <= KINDA_SMALL_NUMBER)
    {
        return 0.0;
    }
    return 1.0 / Hz;
}

FString UPorceTelemetryComponent::ResolveToken() const
{
    const FString LocalToken = AuthToken.TrimStartAndEnd();
    if (!LocalToken.IsEmpty())
    {
        return LocalToken;
    }

    FString Token = FPlatformMisc::GetEnvironmentVariable(TEXT("PORCE_UNREAL_TWIN_TOKEN")).TrimStartAndEnd();
    if (!Token.IsEmpty())
    {
        return Token;
    }
    Token = FPlatformMisc::GetEnvironmentVariable(TEXT("PORCE_UNREAL_TELEMETRY_TOKEN")).TrimStartAndEnd();
    if (!Token.IsEmpty())
    {
        return Token;
    }
    Token = FPlatformMisc::GetEnvironmentVariable(TEXT("PORCE_OBSTACLE_TOKEN")).TrimStartAndEnd();
    return Token;
}

bool UPorceTelemetryComponent::TryNEDToWorldCm(double NorthM, double EastM, double UpM, FVector& OutWorldCm) const
{
    const double A = static_cast<double>(EastFromLocalX);
    const double B = static_cast<double>(EastFromLocalY);
    const double C = static_cast<double>(NorthFromLocalX);
    const double D = static_cast<double>(NorthFromLocalY);
    const double Det = (A * D) - (B * C);

    double LocalXM = 0.0;
    double LocalYM = 0.0;
    if (FMath::Abs(Det) > 1e-6)
    {
        LocalXM = ((EastM * D) - (B * NorthM)) / Det;
        LocalYM = ((A * NorthM) - (EastM * C)) / Det;
    }
    else
    {
        LocalXM = NorthM;
        LocalYM = EastM;
    }

    const double ScaleMPerCm = FMath::Max(FMath::Abs(static_cast<double>(CmToMScale)), 1e-6);
    const FVector OriginCm = IsValid(OriginActor) ? OriginActor->GetActorLocation() : FVector::ZeroVector;

    OutWorldCm = OriginCm;
    OutWorldCm.X += static_cast<float>(LocalXM / ScaleMPerCm);
    OutWorldCm.Y += static_cast<float>(LocalYM / ScaleMPerCm);
    OutWorldCm.Z += static_cast<float>(ObstacleZOffsetCm);
    if (FMath::IsFinite(UpM))
    {
        OutWorldCm.Z += static_cast<float>(UpM / ScaleMPerCm);
    }
    return true;
}

bool UPorceTelemetryComponent::TryLatLonToWorldCm(double LatDeg, double LonDeg, FVector& OutWorldCm) const
{
    const double BaseLatDeg = static_cast<double>(HomeLatDeg);
    const double BaseLonDeg = static_cast<double>(HomeLonDeg);
    if (!FMath::IsFinite(BaseLatDeg) || !FMath::IsFinite(BaseLonDeg) || !FMath::IsFinite(LatDeg) || !FMath::IsFinite(LonDeg))
    {
        return false;
    }

    constexpr double EarthRadiusM = 6371000.0;
    const double BaseLatRad = FMath::DegreesToRadians(BaseLatDeg);
    const double DeltaLatRad = FMath::DegreesToRadians(LatDeg - BaseLatDeg);
    const double DeltaLonRad = FMath::DegreesToRadians(LonDeg - BaseLonDeg);
    const double CosLat = FMath::Max(FMath::Abs(FMath::Cos(BaseLatRad)), 1e-6);

    const double NorthM = DeltaLatRad * EarthRadiusM;
    const double EastM = DeltaLonRad * EarthRadiusM * CosLat;
    return TryNEDToWorldCm(NorthM, EastM, 0.0, OutWorldCm);
}

TSubclassOf<AActor> UPorceTelemetryComponent::ResolveActorClassForType(const FString& RawType) const
{
    const FString TypeKey = RawType.TrimStartAndEnd().ToLower();
    if (TypeKey == TEXT("tower"))
    {
        return TowerActorClass ? TowerActorClass : DefaultObstacleActorClass;
    }
    if (TypeKey == TEXT("cow"))
    {
        return CowActorClass ? CowActorClass : DefaultObstacleActorClass;
    }
    if (TypeKey == TEXT("bike") || TypeKey == TEXT("biker") || TypeKey == TEXT("person") || TypeKey == TEXT("bicycle"))
    {
        return BikerActorClass ? BikerActorClass : DefaultObstacleActorClass;
    }
    return DefaultObstacleActorClass;
}

TSubclassOf<AActor> UPorceTelemetryComponent::ResolveActorClassForState(const FPorceTwinEntityState& State) const
{
    if (SpawnBackend == EPorceTwinSpawnBackend::SemanticProxyInstanced)
    {
        return nullptr;
    }
    if (SpawnBackend == EPorceTwinSpawnBackend::SemanticProxy)
    {
        if (SemanticProxyActorClass != nullptr)
        {
            return SemanticProxyActorClass;
        }
        return APorceSemanticProxyActor::StaticClass();
    }

    return ResolveActorClassForType(State.ClassName);
}

void UPorceTelemetryComponent::StartPollRequest(double NowTs)
{
    if (bRequestInFlight)
    {
        return;
    }
    bLastPollSucceededForTest = false;
    const FString Url = EndpointUrl.TrimStartAndEnd();
    if (Url.IsEmpty())
    {
        return;
    }

    TSharedRef<IHttpRequest, ESPMode::ThreadSafe> Request = FHttpModule::Get().CreateRequest();
    Request->SetURL(Url);
    Request->SetVerb(TEXT("GET"));
    Request->SetHeader(TEXT("Accept"), TEXT("application/json"));
    if (RequestTimeoutS > 0.01f)
    {
        Request->SetTimeout(static_cast<float>(RequestTimeoutS));
    }
    const FString Token = ResolveToken();
    if (!Token.IsEmpty())
    {
        Request->SetHeader(TEXT("X-PORCE-Token"), Token);
    }

    LastPollTs = NowTs;
    LastRequestStartTs = NowTs;
    bRequestInFlight = true;
    Request->OnProcessRequestComplete().BindUObject(this, &UPorceTelemetryComponent::OnPollResponse);
    Request->ProcessRequest();
}

void UPorceTelemetryComponent::OnPollResponse(FHttpRequestPtr Request, FHttpResponsePtr Response, bool bConnectedSuccessfully)
{
    bRequestInFlight = false;
    if (!bConnectedSuccessfully || !Response.IsValid())
    {
        UE_LOG(LogPorceTelemetry, Verbose, TEXT("PORCE Twin V2 poll failed (connection)."));
        return;
    }

    const int32 StatusCode = Response->GetResponseCode();
    if (StatusCode < 200 || StatusCode >= 300)
    {
        UE_LOG(
            LogPorceTelemetry,
            Warning,
            TEXT("PORCE Twin V2 poll status=%d url=%s body=%s"),
            StatusCode,
            Request.IsValid() ? *Request->GetURL() : TEXT(""),
            *Response->GetContentAsString()
        );
        return;
    }

    TSharedPtr<FJsonObject> Root = MakeShared<FJsonObject>();
    TSharedRef<TJsonReader<>> Reader = TJsonReaderFactory<>::Create(Response->GetContentAsString());
    if (!FJsonSerializer::Deserialize(Reader, Root) || !Root.IsValid())
    {
        UE_LOG(LogPorceTelemetry, Verbose, TEXT("PORCE Twin V2 poll invalid JSON response."));
        return;
    }

    ParseUavPose(Root);
    const TArray<TSharedPtr<FJsonValue>>* Obstacles = nullptr;
    if (!Root->TryGetArrayField(TEXT("obstacles"), Obstacles) || Obstacles == nullptr)
    {
        UE_LOG(LogPorceTelemetry, Verbose, TEXT("PORCE Twin V2 poll response has no obstacles array."));
        return;
    }

    const double ResponseNowTs = FPlatformTime::Seconds();
    const double ConservativeTransitAgeS = FMath::Max(0.0, ResponseNowTs - LastRequestStartTs);
    ApplyObstacleBatch(*Obstacles, ResponseNowTs, ConservativeTransitAgeS);
    bLastPollSucceededForTest = true;
}

void UPorceTelemetryComponent::ApplyObstacleBatch(
    const TArray<TSharedPtr<FJsonValue>>& Obstacles,
    double NowTs,
    double ConservativeTransitAgeS
)
{
    for (const TSharedPtr<FJsonValue>& Value : Obstacles)
    {
        if (!Value.IsValid() || Value->Type != EJson::Object)
        {
            continue;
        }
        const TSharedPtr<FJsonObject> Obj = Value->AsObject();
        if (!Obj.IsValid())
        {
            continue;
        }

        FString EntityId;
        if (!Obj->TryGetStringField(TEXT("entity_id"), EntityId))
        {
            Obj->TryGetStringField(TEXT("object_id"), EntityId);
        }
        EntityId = EntityId.TrimStartAndEnd();
        if (EntityId.IsEmpty())
        {
            double FallbackId = -1.0;
            if (Obj->TryGetNumberField(TEXT("id"), FallbackId) && FallbackId >= 0.0)
            {
                EntityId = FString::Printf(TEXT("brain:%d"), static_cast<int32>(FallbackId));
            }
        }
        if (EntityId.IsEmpty())
        {
            continue;
        }

        FString ClassName = TEXT("unknown");
        if (!Obj->TryGetStringField(TEXT("object_type"), ClassName))
        {
            Obj->TryGetStringField(TEXT("type"), ClassName);
        }

        if (ClassName.TrimStartAndEnd().IsEmpty())
        {
            ClassName = TEXT("unknown");
        }

        double LatDeg = 0.0;
        double LonDeg = 0.0;
        const bool bHasLatLon = (
            Obj->TryGetNumberField(TEXT("lat"), LatDeg)
            && Obj->TryGetNumberField(TEXT("lon"), LonDeg)
            && FMath::IsFinite(LatDeg)
            && FMath::IsFinite(LonDeg)
        );

        double WorldNorthM = 0.0;
        double WorldEastM = 0.0;
        double WorldUpM = 0.0;
        bool bHasWorldNed = false;
        const TSharedPtr<FJsonObject>* WorldObj = nullptr;
        if (Obj->TryGetObjectField(TEXT("world_m"), WorldObj) && WorldObj != nullptr && WorldObj->IsValid())
        {
            const bool bHasNorth = (*WorldObj)->TryGetNumberField(TEXT("north"), WorldNorthM);
            const bool bHasEast = (*WorldObj)->TryGetNumberField(TEXT("east"), WorldEastM);
            double UpCandidate = 0.0;
            const bool bHasUp = (
                (*WorldObj)->TryGetNumberField(TEXT("up"), UpCandidate)
                || (*WorldObj)->TryGetNumberField(TEXT("z"), UpCandidate)
            );
            if (bHasNorth && bHasEast && FMath::IsFinite(WorldNorthM) && FMath::IsFinite(WorldEastM))
            {
                bHasWorldNed = true;
                if (bHasUp && FMath::IsFinite(UpCandidate))
                {
                    WorldUpM = UpCandidate;
                }
            }
        }

        if (!bHasWorldNed)
        {
            double NorthCandidate = 0.0;
            double EastCandidate = 0.0;
            const bool bHasNorthCandidate = Obj->TryGetNumberField(TEXT("world_north_m"), NorthCandidate);
            const bool bHasEastCandidate = Obj->TryGetNumberField(TEXT("world_east_m"), EastCandidate);
            if (bHasNorthCandidate && bHasEastCandidate && FMath::IsFinite(NorthCandidate) && FMath::IsFinite(EastCandidate))
            {
                bHasWorldNed = true;
                WorldNorthM = NorthCandidate;
                WorldEastM = EastCandidate;
                double UpCandidate = 0.0;
                if (Obj->TryGetNumberField(TEXT("world_up_m"), UpCandidate) && FMath::IsFinite(UpCandidate))
                {
                    WorldUpM = UpCandidate;
                }
            }
        }

        if (!bHasLatLon && !bHasWorldNed)
        {
            continue;
        }

        double ConfidenceD = 0.0;
        Obj->TryGetNumberField(TEXT("confidence"), ConfidenceD);
        const float Confidence = Clamp01(static_cast<float>(ConfidenceD));

        FString Source;
        Obj->TryGetStringField(TEXT("source"), Source);
        FString SourceSessionId;
        Obj->TryGetStringField(TEXT("source_session_id"), SourceSessionId);
        FString ClockDomain;
        Obj->TryGetStringField(TEXT("clock_domain"), ClockDomain);
        double SourceSequenceD = 0.0;
        const bool bHasSourceSequence = (
            Obj->TryGetNumberField(TEXT("source_sequence"), SourceSequenceD)
            && FMath::IsFinite(SourceSequenceD)
            && SourceSequenceD >= 0.0
        );
        const int64 SourceSequence = bHasSourceSequence
            ? static_cast<int64>(SourceSequenceD)
            : 0;
        FString InformationRole;
        Obj->TryGetStringField(TEXT("information_role"), InformationRole);
        FString FreshnessReason;
        Obj->TryGetStringField(TEXT("freshness_reason"), FreshnessReason);

        bool bFreshnessKnown = false;
        Obj->TryGetBoolField(TEXT("freshness_known"), bFreshnessKnown);
        bool bStale = true;
        Obj->TryGetBoolField(TEXT("stale"), bStale);

        double MeasurementAgeS = 0.0;
        const bool bHasMeasurementAgeS = (
            Obj->TryGetNumberField(TEXT("measurement_age_s"), MeasurementAgeS)
            && FMath::IsFinite(MeasurementAgeS)
            && MeasurementAgeS >= 0.0
        );
        double SourceTimestampS = 0.0;
        const bool bHasSourceTimestampS = (
            Obj->TryGetNumberField(TEXT("source_timestamp_s"), SourceTimestampS)
            && FMath::IsFinite(SourceTimestampS)
        );
        double BrainReceiveTimestampS = 0.0;
        const bool bHasBrainReceiveTimestampS = (
            Obj->TryGetNumberField(TEXT("brain_receive_timestamp_s"), BrainReceiveTimestampS)
            && FMath::IsFinite(BrainReceiveTimestampS)
        );
        double UncertaintyRadius95M = 0.0;
        bool bHasUncertaintyRadius95M = false;
        const TSharedPtr<FJsonObject>* UncertaintyObj = nullptr;
        if (
            Obj->TryGetObjectField(TEXT("uncertainty"), UncertaintyObj)
            && UncertaintyObj != nullptr
            && UncertaintyObj->IsValid()
        )
        {
            bHasUncertaintyRadius95M = (
                (*UncertaintyObj)->TryGetNumberField(TEXT("radius_95_m"), UncertaintyRadius95M)
                && FMath::IsFinite(UncertaintyRadius95M)
                && UncertaintyRadius95M >= 0.0
            );
        }
        bool bRangeClamped = false;
        Obj->TryGetBoolField(TEXT("range_clamped"), bRangeClamped);

        float YawDeg = 0.0f;
        const bool bHasYawDeg = TryGetYawDeg(Obj, YawDeg);

        FString SppaDescriptorJson;
        TryExtractJsonPayload(Obj, TEXT("sppa_descriptor"), TEXT("sppa_descriptor_json"), SppaDescriptorJson);
        FString SppaUpdatePacketJson;
        TryExtractJsonPayload(Obj, TEXT("sppa_update_packet"), TEXT("sppa_update_packet_json"), SppaUpdatePacketJson);

        bool bExpectedVisible = false;
        const bool bHasExpectedVisible = Obj->TryGetBoolField(TEXT("expected_visible"), bExpectedVisible);
        double StaleGrowthRadiusM = 0.0;
        const bool bHasStaleGrowthRadiusM =
            Obj->TryGetNumberField(TEXT("stale_growth_radius_m"), StaleGrowthRadiusM)
            && FMath::IsFinite(StaleGrowthRadiusM)
            && StaleGrowthRadiusM >= 0.0;
        FString Archetype;
        Obj->TryGetStringField(TEXT("sppa_archetype"), Archetype);
        {
            FPorceTwinEntityState& PreState = EntityStates.FindOrAdd(EntityId);
            PreState.EntityId = EntityId;
            if (!Archetype.IsEmpty())
            {
                PreState.Archetype = Archetype;
            }
            PreState.bHasExpectedVisible = bHasExpectedVisible;
            PreState.bExpectedVisible = bExpectedVisible;
            PreState.bHasStaleGrowthRadiusM = bHasStaleGrowthRadiusM;
            PreState.StaleGrowthRadiusM = StaleGrowthRadiusM;
        }

        UpsertObstacle(
            EntityId,
            ClassName,
            bHasLatLon,
            LatDeg,
            LonDeg,
            bHasWorldNed,
            WorldNorthM,
            WorldEastM,
            WorldUpM,
            bHasYawDeg,
            YawDeg,
            Confidence,
            Source,
            SourceSessionId,
            ClockDomain,
            bHasSourceSequence,
            SourceSequence,
            InformationRole,
            FreshnessReason,
            bFreshnessKnown,
            bStale,
            bHasMeasurementAgeS,
            MeasurementAgeS,
            bHasSourceTimestampS,
            SourceTimestampS,
            bHasBrainReceiveTimestampS,
            BrainReceiveTimestampS,
            bHasUncertaintyRadius95M,
            UncertaintyRadius95M,
            bRangeClamped,
            SppaDescriptorJson,
            SppaUpdatePacketJson,
            NowTs,
            ConservativeTransitAgeS
        );

        if (FPorceTwinEntityState* Upserted = EntityStates.Find(EntityId))
        {
            Upserted->bHasExpectedVisible = bHasExpectedVisible;
            Upserted->bExpectedVisible = bExpectedVisible;
            Upserted->bHasStaleGrowthRadiusM = bHasStaleGrowthRadiusM;
            Upserted->StaleGrowthRadiusM = StaleGrowthRadiusM;
        }
    }

    PruneStaleEntities(NowTs);
    if (SpawnBackend == EPorceTwinSpawnBackend::SemanticProxyInstanced)
    {
        ApplyInstancedBatchFromStates();
    }
}

void UPorceTelemetryComponent::UpsertObstacle(
    const FString& EntityId,
    const FString& ClassName,
    bool bHasLatLon,
    double LatDeg,
    double LonDeg,
    bool bHasWorldNed,
    double WorldNorthM,
    double WorldEastM,
    double WorldUpM,
    bool bHasYawDeg,
    float YawDeg,
    float Confidence,
    const FString& Source,
    const FString& SourceSessionId,
    const FString& ClockDomain,
    bool bHasSourceSequence,
    int64 SourceSequence,
    const FString& InformationRole,
    const FString& FreshnessReason,
    bool bFreshnessKnown,
    bool bStale,
    bool bHasMeasurementAgeS,
    double MeasurementAgeS,
    bool bHasSourceTimestampS,
    double SourceTimestampS,
    bool bHasBrainReceiveTimestampS,
    double BrainReceiveTimestampS,
    bool bHasUncertaintyRadius95M,
    double UncertaintyRadius95M,
    bool bRangeClamped,
    const FString& SppaDescriptorJson,
    const FString& SppaUpdatePacketJson,
    double NowTs,
    double ConservativeTransitAgeS
)
{
    const bool bCanUseLatLonForAnchor =
        bHasLatLon && FMath::IsFinite(LatDeg) && FMath::IsFinite(LonDeg);
    const double UpForAnchorM =
        (bHasWorldNed && FMath::IsFinite(WorldUpM)) ? WorldUpM : 0.0;

    FVector MeasuredWorldCm = FVector::ZeroVector;
    bool bHasWorld = false;
    if (bHasWorldNed)
    {
        bHasWorld = TryNEDToWorldCm(WorldNorthM, WorldEastM, WorldUpM, MeasuredWorldCm);
    }
    if (!bHasWorld && bHasLatLon)
    {
        bHasWorld = TryLatLonToWorldCm(LatDeg, LonDeg, MeasuredWorldCm);
    }
    if (!bHasWorld)
    {
        return;
    }

    const FString CleanSppaDescriptorJson = SppaDescriptorJson.TrimStartAndEnd();
    const FString CleanSppaUpdatePacketJson = SppaUpdatePacketJson.TrimStartAndEnd();
    const bool bNewSppaDescriptorJson = !CleanSppaDescriptorJson.IsEmpty();
    const bool bNewSppaUpdatePacketJson = !CleanSppaUpdatePacketJson.IsEmpty();
    const double EffectiveMeasurementAgeS = bHasMeasurementAgeS
        ? FMath::Max(0.0, MeasurementAgeS) + FMath::Max(0.0, ConservativeTransitAgeS)
        : 0.0;
    const double CandidateLastSeenTs = bHasMeasurementAgeS
        ? NowTs - EffectiveMeasurementAgeS
        : NowTs;
    const bool bIncomingAgeIsStale = (
        bHasMeasurementAgeS
        && EffectiveMeasurementAgeS > FMath::Max(0.0, static_cast<double>(StaleAfterS))
    );

    FPorceTwinEntityState* Existing = EntityStates.Find(EntityId);
    bool bCreatedState = false;
    bool bResetForNewStream = false;
    bool bSameObservation = false;
    if (Existing != nullptr)
    {
        const bool bSameSource = Existing->Source.Equals(Source, ESearchCase::IgnoreCase);
        const bool bSameSession = Existing->SourceSessionId == SourceSessionId;
        const bool bComparableStream = bSameSource && bSameSession;
        if (bComparableStream)
        {
            const bool bComparableTimestamp = (
                Existing->bHasSourceTimestampS
                && bHasSourceTimestampS
                && Existing->ClockDomain.Equals(ClockDomain, ESearchCase::IgnoreCase)
            );
            const bool bComparableSequence = Existing->bHasSourceSequence && bHasSourceSequence;
            const bool bComparableBrainReceiveTimestamp = (
                Existing->bHasBrainReceiveTimestampS
                && bHasBrainReceiveTimestampS
            );
            constexpr double TimestampEpsilonS = 1e-6;

            if (
                bComparableTimestamp
                && SourceTimestampS < Existing->LastSourceTimestampS - TimestampEpsilonS
            )
            {
                return;
            }
            if (
                !bComparableTimestamp
                && bComparableBrainReceiveTimestamp
                && BrainReceiveTimestampS < Existing->LastBrainReceiveTimestampS - TimestampEpsilonS
            )
            {
                return;
            }
            if (bComparableSequence && SourceSequence < Existing->LastSourceSequence)
            {
                return;
            }

            if (bComparableTimestamp)
            {
                bSameObservation = FMath::Abs(SourceTimestampS - Existing->LastSourceTimestampS) <= TimestampEpsilonS;
            }
            else if (bComparableBrainReceiveTimestamp)
            {
                bSameObservation = FMath::Abs(BrainReceiveTimestampS - Existing->LastBrainReceiveTimestampS) <= TimestampEpsilonS;
            }
            else if (bComparableSequence)
            {
                bSameObservation = SourceSequence == Existing->LastSourceSequence;
            }

            // Within one source session, a genuinely newer observation must also
            // advance the producer sequence when both ordering fields are present.
            if (!bSameObservation && bComparableSequence && SourceSequence == Existing->LastSourceSequence)
            {
                return;
            }
        }
        else
        {
            bResetForNewStream = true;
        }
    }
    if (Existing == nullptr)
    {
        FPorceTwinEntityState NewState;
        NewState.EntityId = EntityId;
        NewState.SmoothedWorldLocation = MeasuredWorldCm;
        EntityStates.Add(EntityId, NewState);
        Existing = EntityStates.Find(EntityId);
        bCreatedState = true;
    }
    if (Existing == nullptr)
    {
        return;
    }

    const bool bApplyMeasurement = bCreatedState || !bSameObservation;
    const bool bIncomingFreshnessKnown = bFreshnessKnown && bHasMeasurementAgeS;
    const bool bIncomingStale = bStale || !bIncomingFreshnessKnown || bIncomingAgeIsStale;
    if (bSameObservation)
    {
        Existing->FreshnessReason = FreshnessReason;
        Existing->bFreshnessKnown = Existing->bFreshnessKnown && bIncomingFreshnessKnown;
        Existing->bStale = Existing->bStale || bIncomingStale;
        if (bHasMeasurementAgeS)
        {
            Existing->bHasMeasurementAgeS = true;
            Existing->LastMeasurementAgeS = FMath::Max(
                Existing->LastMeasurementAgeS,
                EffectiveMeasurementAgeS
            );
        }
        if (bHasSourceSequence)
        {
            Existing->bHasSourceSequence = true;
            Existing->LastSourceSequence = FMath::Max(Existing->LastSourceSequence, SourceSequence);
        }
    }
    if (bApplyMeasurement)
    {
        Existing->ClassName = ClassName;
        Existing->Source = Source;
        Existing->SourceSessionId = SourceSessionId;
        Existing->ClockDomain = ClockDomain;
        Existing->InformationRole = InformationRole;
        Existing->FreshnessReason = FreshnessReason;
        Existing->bFreshnessKnown = bIncomingFreshnessKnown;
        Existing->bStale = bIncomingStale;
        Existing->bHasMeasurementAgeS = bHasMeasurementAgeS;
        Existing->LastMeasurementAgeS = bHasMeasurementAgeS ? EffectiveMeasurementAgeS : 0.0;
        Existing->bHasBrainReceiveTimestampS = bHasBrainReceiveTimestampS;
        Existing->LastBrainReceiveTimestampS = bHasBrainReceiveTimestampS ? BrainReceiveTimestampS : 0.0;
        Existing->bHasUncertaintyRadius95M = bHasUncertaintyRadius95M;
        Existing->LastUncertaintyRadius95M = bHasUncertaintyRadius95M ? UncertaintyRadius95M : 0.0;
        Existing->bRangeClamped = bRangeClamped;
        Existing->LastConfidence = Confidence;
        Existing->bConfirmed = Confidence >= ConfirmedConfidenceThreshold;
        Existing->bHasSourceTimestampS = bHasSourceTimestampS;
        Existing->LastSourceTimestampS = bHasSourceTimestampS ? SourceTimestampS : 0.0;
        Existing->bHasSourceSequence = bHasSourceSequence;
        Existing->LastSourceSequence = bHasSourceSequence ? SourceSequence : 0;
        Existing->bHasYawDeg = bHasYawDeg;
        if (bHasYawDeg)
        {
            Existing->LastYawDeg = YawDeg;
        }
        if (bNewSppaDescriptorJson)
        {
            Existing->bHasSppaDescriptorJson = true;
            Existing->LastSppaDescriptorJson = CleanSppaDescriptorJson;
        }
        if (bNewSppaUpdatePacketJson)
        {
            Existing->bHasSppaUpdatePacketJson = true;
            Existing->LastSppaUpdatePacketJson = CleanSppaUpdatePacketJson;
        }
        else
        {
            Existing->bHasSppaUpdatePacketJson = false;
            Existing->LastSppaUpdatePacketJson.Reset();
        }

        Existing->LastSeenTs = CandidateLastSeenTs;
        if (bHasLatLon)
        {
            Existing->bHasLatLon = true;
            Existing->LastLatDeg = LatDeg;
            Existing->LastLonDeg = LonDeg;
        }
        // New confirmation: the hazard integral restarts from this observation.
        Existing->HazardIntegral = 0.0;
        Existing->HazardLastAgeS = -1.0;
        if (bResetForNewStream)
        {
            Existing->SmoothedWorldLocation = MeasuredWorldCm;
        }
        else if (!bCreatedState)
        {
            const float Alpha = Existing->bConfirmed
                ? Clamp01(ConfirmedSmoothingAlpha)
                : Clamp01(TentativeSmoothingAlpha);
            Existing->SmoothedWorldLocation = FMath::Lerp(Existing->SmoothedWorldLocation, MeasuredWorldCm, Alpha);
        }
    }
    else
    {
        // Repeated snapshots may make an observation older, never newer or spatially different.
        Existing->LastSeenTs = FMath::Min(Existing->LastSeenTs, CandidateLastSeenTs);
    }
    UpdateGroundFov(*Existing);
    UpdatePiecewiseBelief(*Existing, NowTs);

    if (bBenchmarkDisableActorSpawning)
    {
        if (Existing->SpawnedActor.IsValid())
        {
            DestroySpawnedActorForState(*Existing);
        }
        if (InstancedBatchActor.IsValid())
        {
            DestroyInstancedBatchActor();
        }
        return;
    }

    if (SpawnBackend == EPorceTwinSpawnBackend::SemanticProxyInstanced)
    {
        if (Existing->SpawnedActor.IsValid())
        {
            DestroySpawnedActorForState(*Existing);
        }
        return;
    }

    if (Existing->SpawnedActor.IsValid())
    {
        const TSubclassOf<AActor> DesiredActorClass = ResolveActorClassForState(*Existing);
        const UClass* DesiredClass = DesiredActorClass.Get();
        const UClass* SpawnedClass = Existing->SpawnedActorClass.Get();
        if (
            DesiredClass != SpawnedClass
            || Existing->SpawnedBackend != SpawnBackend
        )
        {
            UE_LOG(
                LogPorceTelemetry,
                Log,
                TEXT("PORCE Twin V2 RESPAWN entity=%s type=%s backend=%s"),
                *EntityId,
                *Existing->ClassName,
                SpawnBackendShortName(SpawnBackend)
            );
            DestroySpawnedActorForState(*Existing);
        }
    }

    if (!Existing->SpawnedActor.IsValid())
    {
        SpawnActorForState(*Existing);
        if (Existing->SpawnedActor.IsValid())
        {
            UE_LOG(
                LogPorceTelemetry,
                Log,
                TEXT(
                    "PORCE Twin V2 SPAWN entity=%s type=%s conf=%.3f world_cm=(%.1f, %.1f, %.1f) "
                    "src_ned_m=(%s, %s, %s) src_latlon=(%s, %s) mode=%s backend=%s"
                ),
                *EntityId,
                *ClassName,
                static_cast<double>(Existing->LastConfidence),
                static_cast<double>(Existing->SmoothedWorldLocation.X),
                static_cast<double>(Existing->SmoothedWorldLocation.Y),
                static_cast<double>(Existing->SmoothedWorldLocation.Z),
                bHasWorldNed ? *FString::SanitizeFloat(WorldNorthM) : TEXT("-"),
                bHasWorldNed ? *FString::SanitizeFloat(WorldEastM) : TEXT("-"),
                bHasWorldNed ? *FString::SanitizeFloat(WorldUpM) : TEXT("-"),
                bHasLatLon ? *FString::SanitizeFloat(LatDeg) : TEXT("-"),
                bHasLatLon ? *FString::SanitizeFloat(LonDeg) : TEXT("-"),
                bCanUseLatLonForAnchor ? TEXT("cesium") : TEXT("local"),
                SpawnBackendShortName(SpawnBackend)
            );
        }
    }

    if (Existing->SpawnedActor.IsValid())
    {
        ConfigureSpawnedActor(*Existing);

        bool bMovedByCesium = false;
        if (bApplyMeasurement && bCanUseLatLonForAnchor)
        {
            if (UCesiumGlobeAnchorComponent* GlobeAnchor = FindOrCreateGlobeAnchor(Existing->SpawnedActor.Get()))
            {
                if (!Existing->bCesiumBaseHeightInitialized)
                {
                    const FVector CurrentLLH = GlobeAnchor->GetLongitudeLatitudeHeight();
                    Existing->CesiumBaseHeightM = FMath::IsFinite(CurrentLLH.Z) ? static_cast<double>(CurrentLLH.Z) : 0.0;
                    Existing->bCesiumBaseHeightInitialized = true;
                }

                const double TargetHeightM = Existing->CesiumBaseHeightM + UpForAnchorM;
                const FVector TargetLLH(
                    static_cast<float>(LonDeg),
                    static_cast<float>(LatDeg),
                    static_cast<float>(TargetHeightM)
                );
                GlobeAnchor->MoveToLongitudeLatitudeHeight(TargetLLH);
                bMovedByCesium = true;
                Existing->SmoothedWorldLocation = Existing->SpawnedActor->GetActorLocation();
            }
        }

        if (!bMovedByCesium)
        {
            Existing->SpawnedActor->SetActorLocation(Existing->SmoothedWorldLocation, false, nullptr, ETeleportType::TeleportPhysics);
        }
        if (Existing->bHasYawDeg)
        {
            FRotator TargetRotation = Existing->SpawnedActor->GetActorRotation();
            TargetRotation.Yaw = Existing->LastYawDeg;
            Existing->SpawnedActor->SetActorRotation(TargetRotation, ETeleportType::TeleportPhysics);
        }
        Existing->SpawnedActor->SetActorHiddenInGame(bHideUnconfirmedActors && !Existing->bConfirmed);
        Existing->SpawnedActor->SetActorEnableCollision(Existing->bConfirmed && !Existing->bStale);
        if (Existing->bStale)
        {
            Existing->SpawnedActor->Tags.Remove(TEXT("PORCE_FRESH"));
            Existing->SpawnedActor->Tags.AddUnique(TEXT("PORCE_STALE"));
        }
        else
        {
            Existing->SpawnedActor->Tags.Remove(TEXT("PORCE_STALE"));
            Existing->SpawnedActor->Tags.AddUnique(TEXT("PORCE_FRESH"));
        }
        if (Existing->bRangeClamped)
        {
            Existing->SpawnedActor->Tags.AddUnique(TEXT("PORCE_RANGE_CLAMPED"));
        }
        else
        {
            Existing->SpawnedActor->Tags.Remove(TEXT("PORCE_RANGE_CLAMPED"));
        }
        if (APorceSemanticProxyActor* SemanticProxy = Cast<APorceSemanticProxyActor>(Existing->SpawnedActor.Get()))
        {
            const double AnnotationAgeS = Existing->bHasMeasurementAgeS
                ? Existing->LastMeasurementAgeS
                : FMath::Max(0.0, NowTs - Existing->LastSeenTs);
            // Out-of-view decision: onboard expected_visible (legacy) or ground Eq. (3) (bGroundFrustum).
            const bool bOutOfView = IsOutOfViewForState(*Existing);
            const double EffectiveRadiusM = ComputeHaloRadiusM(*Existing, AnnotationAgeS, bOutOfView);
            SemanticProxy->SetUncertaintyRadius(static_cast<float>(EffectiveRadiusM));
            SemanticProxy->SetStaleAppearance(
                Existing->bStale,
                static_cast<float>(AnnotationAgeS),
                bGroundFrustum ? true : Existing->bHasExpectedVisible,
                bGroundFrustum ? !bOutOfView : Existing->bExpectedVisible,
                ResolveBeliefOverride(*Existing)
            );
        }
        else if (Existing->SpawnedActor.IsValid())
        {
            ApplyGenericDemotionVisual(*Existing, NowTs);
        }
    }
}

void UPorceTelemetryComponent::PruneStaleEntities(double NowTs)
{
    const double KeepS = FMath::Max(0.05, static_cast<double>(DespawnAfterS));
    TArray<FString> ToRemove;
    ToRemove.Reserve(EntityStates.Num());
    for (TPair<FString, FPorceTwinEntityState>& Pair : EntityStates)
    {
        FPorceTwinEntityState& State = Pair.Value;
        const double ObservationAgeS = FMath::Max(0.0, NowTs - State.LastSeenTs);
        State.bStale = State.bStale || !State.bFreshnessKnown || ObservationAgeS > FMath::Max(0.0, static_cast<double>(StaleAfterS));
        UpdateGroundFov(State);
        UpdatePiecewiseBelief(State, NowTs);
        if (State.SpawnedActor.IsValid())
        {
            if (State.bStale)
            {
                State.SpawnedActor->Tags.Remove(TEXT("PORCE_FRESH"));
                State.SpawnedActor->Tags.AddUnique(TEXT("PORCE_STALE"));
                State.SpawnedActor->SetActorEnableCollision(false);
                if (APorceSemanticProxyActor* SemanticProxy = Cast<APorceSemanticProxyActor>(State.SpawnedActor.Get()))
                {
                    const bool bOutOfView = IsOutOfViewForState(State);
                    const double EffectiveRadiusM = ComputeHaloRadiusM(State, ObservationAgeS, bOutOfView);
                    SemanticProxy->SetUncertaintyRadius(static_cast<float>(EffectiveRadiusM));
                    SemanticProxy->SetStaleAppearance(
                        true,
                        static_cast<float>(ObservationAgeS),
                        bGroundFrustum ? true : State.bHasExpectedVisible,
                        bGroundFrustum ? !bOutOfView : State.bExpectedVisible,
                        ResolveBeliefOverride(State)
                    );
                }
                else
                {
                    ApplyGenericDemotionVisual(State, NowTs);
                }
            }
        }
        if (ObservationAgeS <= KeepS)
        {
            continue;
        }
        GenericDemotionVisuals.Remove(Pair.Key);
        if (State.SpawnedActor.IsValid())
        {
            State.SpawnedActor->Destroy();
        }
        ToRemove.Add(Pair.Key);
    }
    for (const FString& Key : ToRemove)
    {
        EntityStates.Remove(Key);
    }
}

void UPorceTelemetryComponent::DestroyAllSpawnedActors()
{
    GenericDemotionVisuals.Reset();
    for (TPair<FString, FPorceTwinEntityState>& Pair : EntityStates)
    {
        DestroySpawnedActorForState(Pair.Value);
    }
}

void UPorceTelemetryComponent::DestroySpawnedActorForState(FPorceTwinEntityState& State)
{
    if (State.SpawnedActor.IsValid())
    {
        State.SpawnedActor->Destroy();
    }
    State.SpawnedActor.Reset();
    State.SpawnedActorClass = nullptr;
    State.SpawnedBackend = SpawnBackend;
}

void UPorceTelemetryComponent::DestroyInstancedBatchActor()
{
    if (InstancedBatchActor.IsValid())
    {
        InstancedBatchActor->Destroy();
    }
    InstancedBatchActor.Reset();
}

AActor* UPorceTelemetryComponent::SpawnActorForState(FPorceTwinEntityState& State)
{
    UWorld* World = GetWorld();
    if (World == nullptr)
    {
        return nullptr;
    }

    TSubclassOf<AActor> ActorClass = ResolveActorClassForState(State);
    if (ActorClass == nullptr)
    {
        return nullptr;
    }

    FRotator SpawnRotation = FRotator::ZeroRotator;
    if (State.bHasYawDeg)
    {
        SpawnRotation.Yaw = State.LastYawDeg;
    }

    FActorSpawnParameters SpawnParams;
    SpawnParams.Owner = GetOwner();
    SpawnParams.SpawnCollisionHandlingOverride = ESpawnActorCollisionHandlingMethod::AlwaysSpawn;
    AActor* Spawned = World->SpawnActor<AActor>(
        ActorClass,
        State.SmoothedWorldLocation,
        SpawnRotation,
        SpawnParams
    );

    if (IsValid(Spawned))
    {
        State.SpawnedActor = Spawned;
        State.SpawnedActorClass = ActorClass;
        State.SpawnedBackend = SpawnBackend;
        ConfigureSpawnedActor(State);
    }
    return Spawned;
}

void UPorceTelemetryComponent::ConfigureSpawnedActor(FPorceTwinEntityState& State)
{
    AActor* Actor = State.SpawnedActor.Get();
    if (!IsValid(Actor))
    {
        return;
    }

    Actor->Tags.AddUnique(TEXT("PORCE_TWIN_MANAGED"));
    Actor->Tags.AddUnique(*FString::Printf(TEXT("PORCE_ENTITY_%s"), *State.EntityId));

    if (APorceSemanticProxyActor* ProxyActor = Cast<APorceSemanticProxyActor>(Actor))
    {
        if (SpawnBackend == EPorceTwinSpawnBackend::SemanticProxy)
        {
            if (State.bHasSppaUpdatePacketJson && ProxyActor->ApplyProxyUpdatePacketJson(State.LastSppaUpdatePacketJson, State.bConfirmed))
            {
                return;
            }
            if (State.bHasSppaDescriptorJson && ProxyActor->ConfigureProxyFromDescriptorJson(State.LastSppaDescriptorJson, State.bConfirmed))
            {
                return;
            }
        }
        ProxyActor->ConfigureProxy(State.ClassName, State.LastConfidence, State.bConfirmed);
    }
}

APorceSemanticProxyInstancedBatchActor* UPorceTelemetryComponent::EnsureInstancedBatchActor()
{
    if (InstancedBatchActor.IsValid())
    {
        return InstancedBatchActor.Get();
    }

    UWorld* World = GetWorld();
    if (World == nullptr)
    {
        return nullptr;
    }

    TSubclassOf<APorceSemanticProxyInstancedBatchActor> ActorClass = SemanticProxyInstancedBatchActorClass;
    if (ActorClass == nullptr)
    {
        ActorClass = APorceSemanticProxyInstancedBatchActor::StaticClass();
    }

    FActorSpawnParameters SpawnParams;
    SpawnParams.Owner = GetOwner();
    SpawnParams.SpawnCollisionHandlingOverride = ESpawnActorCollisionHandlingMethod::AlwaysSpawn;
    APorceSemanticProxyInstancedBatchActor* Spawned = World->SpawnActor<APorceSemanticProxyInstancedBatchActor>(
        ActorClass,
        FVector::ZeroVector,
        FRotator::ZeroRotator,
        SpawnParams
    );
    if (IsValid(Spawned))
    {
        Spawned->Tags.AddUnique(TEXT("PORCE_TWIN_MANAGED"));
        Spawned->Tags.AddUnique(TEXT("PORCE_SPPA_INSTANCED_LIVE_BACKEND"));
        InstancedBatchActor = Spawned;
    }
    return Spawned;
}

void UPorceTelemetryComponent::ApplyInstancedBatchFromStates()
{
    if (bBenchmarkDisableActorSpawning)
    {
        DestroyInstancedBatchActor();
        return;
    }

    APorceSemanticProxyInstancedBatchActor* BatchActor = EnsureInstancedBatchActor();
    if (!IsValid(BatchActor))
    {
        return;
    }

    TArray<TSharedPtr<FJsonValue>> Obstacles;
    Obstacles.Reserve(EntityStates.Num());
    for (const TPair<FString, FPorceTwinEntityState>& Pair : EntityStates)
    {
        const FPorceTwinEntityState& State = Pair.Value;
        TSharedPtr<FJsonObject> Obj = MakeShared<FJsonObject>();
        Obj->SetStringField(TEXT("entity_id"), State.EntityId);
        Obj->SetStringField(TEXT("object_type"), State.ClassName);
        Obj->SetNumberField(TEXT("confidence"), static_cast<double>(State.LastConfidence));
        Obj->SetBoolField(TEXT("freshness_known"), State.bFreshnessKnown);
        Obj->SetBoolField(TEXT("stale"), State.bStale);
        Obj->SetStringField(TEXT("source"), State.Source);
        Obj->SetStringField(TEXT("information_role"), State.InformationRole);
        Obj->SetStringField(TEXT("freshness_reason"), State.FreshnessReason);
        Obj->SetBoolField(TEXT("range_clamped"), State.bRangeClamped);
        if (State.bHasMeasurementAgeS)
        {
            Obj->SetNumberField(TEXT("measurement_age_s"), State.LastMeasurementAgeS);
        }
        if (State.bHasSourceTimestampS)
        {
            Obj->SetNumberField(TEXT("source_timestamp_s"), State.LastSourceTimestampS);
        }
        if (State.bHasBrainReceiveTimestampS)
        {
            Obj->SetNumberField(TEXT("brain_receive_timestamp_s"), State.LastBrainReceiveTimestampS);
        }
        if (State.bHasUncertaintyRadius95M)
        {
            TSharedPtr<FJsonObject> Uncertainty = MakeShared<FJsonObject>();
            Uncertainty->SetNumberField(TEXT("radius_95_m"), State.LastUncertaintyRadius95M);
            Obj->SetObjectField(TEXT("uncertainty"), Uncertainty);
        }

        TSharedPtr<FJsonObject> WorldCm = MakeShared<FJsonObject>();
        WorldCm->SetNumberField(TEXT("x"), static_cast<double>(State.SmoothedWorldLocation.X));
        WorldCm->SetNumberField(TEXT("y"), static_cast<double>(State.SmoothedWorldLocation.Y));
        WorldCm->SetNumberField(TEXT("z"), static_cast<double>(State.SmoothedWorldLocation.Z));
        Obj->SetObjectField(TEXT("world_cm"), WorldCm);

        if (State.bHasYawDeg)
        {
            Obj->SetNumberField(TEXT("yaw_deg"), static_cast<double>(State.LastYawDeg));
        }
        if (State.bHasSppaDescriptorJson)
        {
            Obj->SetStringField(TEXT("sppa_descriptor_json"), State.LastSppaDescriptorJson);
        }
        if (State.bHasSppaUpdatePacketJson)
        {
            Obj->SetStringField(TEXT("sppa_update_packet_json"), State.LastSppaUpdatePacketJson);
        }

        // The HISM backend cannot yet render a per-instance stale marker safely.
        // Omit stale/unknown instances so they are never represented as fresh geometry.
        if (!State.bStale)
        {
            Obstacles.Add(MakeShared<FJsonValueObject>(Obj));
        }
    }

    TSharedPtr<FJsonObject> Root = MakeShared<FJsonObject>();
    Root->SetArrayField(TEXT("obstacles"), Obstacles);
    FString Payload;
    TSharedRef<TJsonWriter<>> Writer = TJsonWriterFactory<>::Create(&Payload);
    if (FJsonSerializer::Serialize(Root.ToSharedRef(), Writer))
    {
        BatchActor->ApplyObstacleBatchJson(Payload);
    }
}

void UPorceTelemetryComponent::RebuildSpawnedActorsForCurrentBackend()
{
    DestroyAllSpawnedActors();
    DestroyInstancedBatchActor();

    if (SpawnBackend == EPorceTwinSpawnBackend::SemanticProxyInstanced)
    {
        ApplyInstancedBatchFromStates();
        return;
    }

    for (TPair<FString, FPorceTwinEntityState>& Pair : EntityStates)
    {
        SpawnActorForState(Pair.Value);
    }
}

void UPorceTelemetryComponent::ApplyConfiguredSpawnBackendFromEnvironment()
{
    const FString RawBackend = FPlatformMisc::GetEnvironmentVariable(TEXT("PORCE_UNREAL_TWIN_SPAWN_BACKEND")).TrimStartAndEnd();
    if (RawBackend.IsEmpty())
    {
        return;
    }

    if (IsSemanticProxyInstancedBackendName(RawBackend))
    {
        SpawnBackend = EPorceTwinSpawnBackend::SemanticProxyInstanced;
    }
    else if (IsSemanticProxyBackendName(RawBackend))
    {
        SpawnBackend = EPorceTwinSpawnBackend::SemanticProxy;
    }
    else
    {
        SpawnBackend = EPorceTwinSpawnBackend::UnrealAssets;
    }
}

void UPorceTelemetryComponent::InstallSpawnBackendSwitchUI()
{
    if (!bShowSpawnBackendSwitchUI || SpawnBackendSwitchWidget.IsValid())
    {
        return;
    }
    if (GEngine == nullptr || GEngine->GameViewport == nullptr)
    {
        return;
    }

    TWeakObjectPtr<UPorceTelemetryComponent> WeakThis(this);
    SpawnBackendSwitchWidget =
        SNew(SWeakWidget)
        .PossiblyNullContent(
            SNew(SBorder)
            .Padding(8.0f)
            .HAlign(HAlign_Left)
            .VAlign(VAlign_Top)
            [
                SNew(SButton)
                .ToolTipText(FText::FromString(TEXT("Toggle PORCE Twin spawn backend")))
                .OnClicked_Lambda([WeakThis]()
                {
                    if (WeakThis.IsValid())
                    {
                        WeakThis->ToggleSpawnBackend();
                    }
                    return FReply::Handled();
                })
                [
                    SAssignNew(SpawnBackendSwitchText, STextBlock)
                    .Text_Lambda([WeakThis]()
                    {
                        return WeakThis.IsValid()
                            ? WeakThis->GetSpawnBackendSwitchText()
                            : FText::FromString(TEXT("PORCE Twin: unavailable"));
                    })
                ]
            ]
        );

    GEngine->GameViewport->AddViewportWidgetContent(SpawnBackendSwitchWidget.ToSharedRef(), 20);
}

void UPorceTelemetryComponent::RemoveSpawnBackendSwitchUI()
{
    if (GEngine != nullptr && GEngine->GameViewport != nullptr && SpawnBackendSwitchWidget.IsValid())
    {
        GEngine->GameViewport->RemoveViewportWidgetContent(SpawnBackendSwitchWidget.ToSharedRef());
    }
    SpawnBackendSwitchWidget.Reset();
    SpawnBackendSwitchText.Reset();
}

FText UPorceTelemetryComponent::GetSpawnBackendSwitchText() const
{
    const TCHAR* BackendText = TEXT("Unreal Assets");
    if (SpawnBackend == EPorceTwinSpawnBackend::SemanticProxy)
    {
        BackendText = TEXT("SPPA Actor");
    }
    else if (SpawnBackend == EPorceTwinSpawnBackend::SemanticProxyInstanced)
    {
        BackendText = TEXT("SPPA HISM");
    }
    return FText::FromString(FString::Printf(TEXT("PORCE Twin: %s"), BackendText));
}

void UPorceTelemetryComponent::ResetGenericDemotionVisuals()
{
    GenericDemotionVisuals.Reset();
}

void UPorceTelemetryComponent::ApplyGenericDemotionVisual(FPorceTwinEntityState& State, double NowTs)
{
    AActor* Actor = State.SpawnedActor.Get();
    if (!IsValid(Actor))
    {
        return;
    }
    // The semantic proxy backend has its own demotion path; never double-apply.
    if (Cast<APorceSemanticProxyActor>(Actor) != nullptr)
    {
        return;
    }
    USceneComponent* Root = Actor->GetRootComponent();

    FGenericDemotionVisualState& Visual = GenericDemotionVisuals.FindOrAdd(State.EntityId);

    const double AgeS = State.bHasMeasurementAgeS
        ? State.LastMeasurementAgeS
        : FMath::Max(0.0, NowTs - State.LastSeenTs);

    // --- 1) Saturation demotion on any mesh component (works for detailed
    //        static-mesh actors such as the lattice tower, not only proxies).
    if (State.bStale)
    {
        if (!Visual.bTintApplied)
        {
            Visual.SavedSlotColors.Reset();
            TArray<UStaticMeshComponent*> MeshComponents;
            Actor->GetComponents<UStaticMeshComponent>(MeshComponents);
            for (UStaticMeshComponent* MeshComponent : MeshComponents)
            {
                if (!IsValid(MeshComponent) || MeshComponent == Visual.SphereComponent.Get())
                {
                    continue;
                }
                const int32 NumMaterials = MeshComponent->GetNumMaterials();
                for (int32 SlotIndex = 0; SlotIndex < NumMaterials; ++SlotIndex)
                {
                    UMaterialInterface* BaseMaterial = MeshComponent->GetMaterial(SlotIndex);
                    if (BaseMaterial == nullptr)
                    {
                        continue;
                    }
                    UMaterialInstanceDynamic* DynamicMaterial = Cast<UMaterialInstanceDynamic>(BaseMaterial);
                    if (DynamicMaterial == nullptr)
                    {
                        DynamicMaterial = MeshComponent->CreateDynamicMaterialInstance(SlotIndex, BaseMaterial);
                    }
                    if (DynamicMaterial == nullptr)
                    {
                        continue;
                    }
                    FLinearColor OriginalColor(0.55f, 0.55f, 0.58f, 1.0f);
                    const FLinearColor ReadColor = DynamicMaterial->K2_GetVectorParameterValue(TEXT("Color"));
                    if (ReadColor != FLinearColor::Black)
                    {
                        OriginalColor = ReadColor;
                    }
                    Visual.SavedSlotColors.Add(MakeTuple(
                        TWeakObjectPtr<UStaticMeshComponent>(MeshComponent), SlotIndex, OriginalColor));
                    FLinearColor StaleColor = OriginalColor;
                    const float Desaturate = 0.85f;
                    StaleColor.R = FMath::Lerp(StaleColor.R, 0.22f, Desaturate);
                    StaleColor.G = FMath::Lerp(StaleColor.G, 0.22f, Desaturate);
                    StaleColor.B = FMath::Lerp(StaleColor.B, 0.22f, Desaturate);
                    DynamicMaterial->SetVectorParameterValue(TEXT("Color"), StaleColor);
                }
            }
            Visual.bTintApplied = true;
        }
    }
    else if (Visual.bTintApplied)
    {
        for (const TTuple<TWeakObjectPtr<UStaticMeshComponent>, int32, FLinearColor>& Entry : Visual.SavedSlotColors)
        {
            UStaticMeshComponent* MeshComponent = Entry.Get<0>().Get();
            if (!IsValid(MeshComponent))
            {
                continue;
            }
            if (UMaterialInstanceDynamic* DynamicMaterial = Cast<UMaterialInstanceDynamic>(
                    MeshComponent->GetMaterial(Entry.Get<1>())))
            {
                DynamicMaterial->SetVectorParameterValue(TEXT("Color"), Entry.Get<2>());
            }
        }
        Visual.SavedSlotColors.Reset();
        Visual.bTintApplied = false;
    }

    // --- 2) Age annotation. Expected-visible silence is anomalous and stays
    //        attention orange; geometrically explained out-of-view aging is
    //        demoted to a muted gray with an explicit suffix.
    if (IsValid(Root))
    {
        UTextRenderComponent* Annotation = Visual.AnnotationComponent.Get();
        if (State.bStale)
        {
            if (!IsValid(Annotation))
            {
                Annotation = NewObject<UTextRenderComponent>(Actor, TEXT("PORCE_GenericAgeAnnotation"));
                if (IsValid(Annotation))
                {
                    Annotation->SetupAttachment(Root);
                    Annotation->SetMobility(EComponentMobility::Movable);
                    Annotation->SetHorizontalAlignment(EHTA_Center);
                    Annotation->SetVerticalAlignment(EVRTA_TextBottom);
                    Annotation->SetWorldSize(80.0f);
                    Annotation->SetRelativeRotation(FRotator(0.0f, 180.0f, 0.0f));
                    Annotation->RegisterComponent();
                    Visual.AnnotationComponent = Annotation;
                }
            }
            if (IsValid(Annotation))
            {
                const bool bOutOfView = IsOutOfViewForState(State);
                const FColor TextColor = bOutOfView ? FColor(170, 170, 170) : FColor(255, 150, 40);
                Annotation->SetTextRenderColor(TextColor);
                const FString AgeText = bOutOfView
                    ? FString::Printf(TEXT("STALE %d s (out of view)"), FMath::Max(0, FMath::RoundToInt(AgeS)))
                    : FString::Printf(TEXT("STALE %d s"), FMath::Max(0, FMath::RoundToInt(AgeS)));
                Annotation->SetText(FText::FromString(AgeText));

                float AnchorZ = 100.0f;
                const FBox ComponentsBounds = Actor->CalculateComponentsBoundingBoxInLocalSpace(true);
                if (ComponentsBounds.IsValid)
                {
                    AnchorZ = FMath::Max(AnchorZ, static_cast<float>(ComponentsBounds.Max.Z) + 30.0f);
                }
                Annotation->SetRelativeLocation(FVector(0.0f, 0.0f, AnchorZ));
                Annotation->SetHiddenInGame(false);
            }
        }
        else if (IsValid(Annotation))
        {
            Annotation->SetHiddenInGame(true);
        }
    }

    // --- 3) Bounded uncertainty volume. Stale dynamic tracks may publish a
    //        time-grown radius (stale_growth_radius_m); live entities keep the
    //        measured radius_95_m. The volume is shown whenever a radius is
    //        known, not only when stale.
    double RadiusM = 0.0;
    if (State.bStale && State.bHasStaleGrowthRadiusM)
    {
        RadiusM = State.StaleGrowthRadiusM;
    }
    else if (State.bHasUncertaintyRadius95M)
    {
        RadiusM = State.LastUncertaintyRadius95M;
    }

    if (IsValid(Root))
    {
        UStaticMeshComponent* Sphere = Visual.SphereComponent.Get();
        if (RadiusM > 0.0)
        {
            if (!IsValid(Sphere))
            {
                UStaticMesh* SphereMesh = Cast<UStaticMesh>(StaticLoadObject(
                    UStaticMesh::StaticClass(), nullptr, TEXT("/Engine/BasicShapes/Sphere.Sphere")));
                if (SphereMesh != nullptr)
                {
                    Sphere = NewObject<UStaticMeshComponent>(Actor, TEXT("PORCE_GenericUncertaintyVolume"));
                    if (IsValid(Sphere))
                    {
                        Sphere->SetupAttachment(Root);
                        Sphere->SetMobility(EComponentMobility::Movable);
                        Sphere->SetStaticMesh(SphereMesh);
                        Sphere->SetCollisionEnabled(ECollisionEnabled::NoCollision);
                        Sphere->SetCastShadow(false);
                        UMaterialInterface* TranslucentBase = LoadObject<UMaterialInterface>(
                            nullptr, TEXT("/Game/M_SPPA_UncertaintyVolume.M_SPPA_UncertaintyVolume"));
                        if (TranslucentBase != nullptr)
                        {
                            Sphere->SetMaterial(0, TranslucentBase);
                        }
                        Sphere->RegisterComponent();
                        Visual.SphereComponent = Sphere;
                    }
                }
            }
            if (IsValid(Sphere))
            {
                const float DiameterScale = static_cast<float>(RadiusM) * 2.0f;
                Sphere->SetRelativeScale3D(FVector(DiameterScale));
                Sphere->SetHiddenInGame(false);
            }
        }
        else if (IsValid(Sphere))
        {
            Sphere->SetHiddenInGame(true);
        }
    }
}

// -------------------------------------------------------------------------------------------------
// Ground-side epistemic contract (opt-in). With bGroundFrustum, bPiecewiseBelief and EpistemicCsvPath
// left at their defaults none of the functions below changes the legacy behaviour.
// -------------------------------------------------------------------------------------------------

bool UPorceTelemetryComponent::EvaluateGroundFrustumForTest(
    double UavLatDeg, double UavLonDeg, double UavAltAglM, double UavYawDeg, double UavPitchDeg, double UavRollDeg,
    double ObsLatDeg, double ObsLonDeg, double ObsHeightM,
    double MountYawDeg, double MountPitchDeg, double MountRollDeg,
    double VFovDeg, double Aspect, double DMinM, double DMaxM, double MarginDeg)
{
    PorceEpistemic::FGroundFrustumParams Params;
    Params.MountYawDeg = MountYawDeg;
    Params.MountPitchDeg = MountPitchDeg;
    Params.MountRollDeg = MountRollDeg;
    Params.VFovDeg = VFovDeg;
    Params.Aspect = Aspect;
    Params.DMinM = DMinM;
    Params.DMaxM = DMaxM;
    Params.MarginDeg = MarginDeg;
    return PorceEpistemic::GroundFrustumVisibility(
        UavLatDeg, UavLonDeg, UavAltAglM, UavYawDeg, UavPitchDeg, UavRollDeg, ObsLatDeg, ObsLonDeg, ObsHeightM, Params
    ).bVisible;
}

void UPorceTelemetryComponent::ParseUavPose(const TSharedPtr<FJsonObject>& Root)
{
    if (!Root.IsValid())
    {
        return;
    }
    const TSharedPtr<FJsonObject>* PoseObj = nullptr;
    if (
        !(Root->TryGetObjectField(TEXT("uav_pose"), PoseObj) || Root->TryGetObjectField(TEXT("pose"), PoseObj))
        || PoseObj == nullptr
        || !PoseObj->IsValid()
    )
    {
        return;
    }
    const TSharedPtr<FJsonObject>& Pose = *PoseObj;
    auto GetNumber = [&Pose](const TCHAR* A, const TCHAR* B, double& Out) -> bool
    {
        return (Pose->TryGetNumberField(A, Out) || Pose->TryGetNumberField(B, Out)) && FMath::IsFinite(Out);
    };
    double Lat = 0.0, Lon = 0.0, Alt = 0.0, Yaw = 0.0, Pitch = 0.0, Roll = 0.0, Ts = 0.0;
    if (
        !GetNumber(TEXT("lat"), TEXT("lat_deg"), Lat)
        || !GetNumber(TEXT("lon"), TEXT("lon_deg"), Lon)
        || !GetNumber(TEXT("alt_msl"), TEXT("alt_msl_m"), Alt)
        || !GetNumber(TEXT("yaw"), TEXT("yaw_deg"), Yaw)
        || !GetNumber(TEXT("pitch"), TEXT("pitch_deg"), Pitch)
        || !GetNumber(TEXT("roll"), TEXT("roll_deg"), Roll)
    )
    {
        return;
    }
    const bool bHasTs = GetNumber(TEXT("t_unix"), TEXT("timestamp_s"), Ts);
    if (LastUavPose.bValid && bHasTs && Ts < LastUavPose.TimestampS)
    {
        return; // never step back to an older pose
    }
    LastUavPose.bValid = true;
    LastUavPose.TimestampS = bHasTs ? Ts : 0.0;
    LastUavPose.LatDeg = Lat;
    LastUavPose.LonDeg = Lon;
    LastUavPose.AltMslM = Alt;
    LastUavPose.YawDeg = Yaw;
    LastUavPose.PitchDeg = Pitch;
    LastUavPose.RollDeg = Roll;
}

void UPorceTelemetryComponent::UpdateGroundFov(FPorceTwinEntityState& State) const
{
    if (!bGroundFrustum)
    {
        return;
    }
    if (!State.bHasLatLon)
    {
        // No geodetic position to test: fall back to the onboard flag (IsOutOfViewForState).
        State.bHasGroundFov = false;
        return;
    }
    State.bHasGroundFov = true;
    if (!LastUavPose.bValid)
    {
        State.bGroundFov = false; // no pose received yet: nothing can be expected to be in view
        return;
    }
    const double* HeightPtr = ArchetypeHeightM.Find(State.Archetype);
    const double ObjectHeightM = HeightPtr != nullptr ? *HeightPtr : DefaultObjectHeightM;
    PorceEpistemic::FGroundFrustumParams Params;
    Params.MountYawDeg = CameraMountYawDeg;
    Params.MountPitchDeg = CameraMountPitchDeg;
    Params.MountRollDeg = CameraMountRollDeg;
    Params.VFovDeg = CameraVFovDeg;
    Params.Aspect = CameraAspect;
    Params.DMinM = FrustumMinRangeM;
    Params.DMaxM = FrustumMaxRangeM;
    Params.MarginDeg = FrustumMarginDeg;
    State.bGroundFov = PorceEpistemic::GroundFrustumVisibility(
        LastUavPose.LatDeg,
        LastUavPose.LonDeg,
        LastUavPose.AltMslM - TerrainMslM,
        LastUavPose.YawDeg,
        LastUavPose.PitchDeg,
        LastUavPose.RollDeg,
        State.LastLatDeg,
        State.LastLonDeg,
        FrustumTargetHeightFraction * ObjectHeightM,
        Params
    ).bVisible;
}

bool UPorceTelemetryComponent::IsOutOfViewForState(const FPorceTwinEntityState& State) const
{
    if (bGroundFrustum && State.bHasGroundFov)
    {
        return !State.bGroundFov;
    }
    return State.bHasExpectedVisible && !State.bExpectedVisible;
}

double UPorceTelemetryComponent::ComputeHaloRadiusM(const FPorceTwinEntityState& State, double AgeS, bool bOutOfView) const
{
    // Eq. (6): r_halo(t) = min(r_halo_max, kappa_vis * R_95(d) + v_halo(sigma_i) * max(0, dt - tau_s))
    constexpr double KappaVis = 0.10;
    constexpr double MaxHaloRadiusM = 4.50;
    const double BaseHaloM = State.bHasUncertaintyRadius95M
        ? (KappaVis * State.LastUncertaintyRadius95M)
        : 2.30;
    double EffectiveRadiusM = BaseHaloM;
    if (State.bStale && !bOutOfView)
    {
        if (State.bHasStaleGrowthRadiusM && (KappaVis * State.StaleGrowthRadiusM) > BaseHaloM)
        {
            EffectiveRadiusM = FMath::Min(MaxHaloRadiusM, KappaVis * State.StaleGrowthRadiusM);
        }
        else
        {
            const double ExcessStaleS = FMath::Max(0.0, AgeS - FMath::Max(0.0, static_cast<double>(StaleAfterS)));
            EffectiveRadiusM = FMath::Min(MaxHaloRadiusM, BaseHaloM + 0.55 * ExcessStaleS);
        }
    }
    return EffectiveRadiusM;
}

void UPorceTelemetryComponent::UpdatePiecewiseBelief(FPorceTwinEntityState& State, double NowTs)
{
    if (!bPiecewiseBelief)
    {
        return;
    }
    const double AgeS = FMath::Max(0.0, NowTs - State.LastSeenTs);
    const double TauS = FMath::Max(0.0, static_cast<double>(StaleAfterS));
    const double LambdaPost = IsOutOfViewForState(State) ? LambdaOutOfFov : LambdaInFrustumUnconfirmed;
    if (State.HazardLastAgeS < 0.0)
    {
        State.HazardIntegral = PorceEpistemic::PiecewiseHazardIncrement(0.0, AgeS, TauS, LambdaLive, LambdaPost);
        State.HazardLastAgeS = AgeS;
    }
    else if (AgeS > State.HazardLastAgeS)
    {
        State.HazardIntegral += PorceEpistemic::PiecewiseHazardIncrement(State.HazardLastAgeS, AgeS, TauS, LambdaLive, LambdaPost);
        State.HazardLastAgeS = AgeS;
    }
}

double UPorceTelemetryComponent::ComputeEq5BeliefAsShipped(const FPorceTwinEntityState& State, double AgeS) const
{
    // Closed form used by APorceSemanticProxyActor::SetStaleAppearance: lambda of the CURRENT state times the
    // whole post-tau_s age (not continuous when the state changes). Logged for comparison only.
    const double TauS = FMath::Max(0.0, static_cast<double>(StaleAfterS));
    const double LambdaPost = !State.bStale
        ? LambdaLive
        : (IsOutOfViewForState(State) ? LambdaOutOfFov : LambdaInFrustumUnconfirmed);
    return FMath::Exp(-(LambdaLive * FMath::Min(AgeS, TauS) + LambdaPost * FMath::Max(0.0, AgeS - TauS)));
}

float UPorceTelemetryComponent::ResolveBeliefOverride(const FPorceTwinEntityState& State) const
{
    if (!bPiecewiseBelief)
    {
        return -1.0f;
    }
    return static_cast<float>(FMath::Exp(-State.HazardIntegral));
}

void UPorceTelemetryComponent::OpenEpistemicCsv()
{
    CloseEpistemicCsv();
    const FString Path = EpistemicCsvPath.TrimStartAndEnd();
    if (Path.IsEmpty())
    {
        return;
    }
    IPlatformFile& PlatformFile = FPlatformFileManager::Get().GetPlatformFile();
    PlatformFile.CreateDirectoryTree(*FPaths::GetPath(Path));
    EpistemicCsvHandle = PlatformFile.OpenWrite(*Path, false, true);
    if (EpistemicCsvHandle == nullptr)
    {
        UE_LOG(LogPorceTelemetry, Warning, TEXT("PORCE Twin V2 could not open epistemic CSV %s"), *Path);
        return;
    }
    const FTCHARToUTF8 Header(TEXT(
        "unix_s,mono_s,entity_id,archetype,state,stale,age_s,ground_frustum,fov_ground,has_ev,ev_last,"
        "belief_piecewise,belief_eq5_shipped,belief_displayed,halo_r_m,ent_lat,ent_lon,"
        "pose_valid,pose_t_s,pose_lat,pose_lon,pose_alt_msl,pose_yaw,pose_pitch,pose_roll,spawned\n"));
    EpistemicCsvHandle->Write(reinterpret_cast<const uint8*>(Header.Get()), Header.Length());
    EpistemicCsvHandle->Flush();
    LastEpistemicCsvTs = -1.0;
    EpistemicCsvRows = 0;
    UE_LOG(LogPorceTelemetry, Log, TEXT("PORCE Twin V2 epistemic CSV -> %s"), *Path);
}

void UPorceTelemetryComponent::CloseEpistemicCsv()
{
    if (EpistemicCsvHandle != nullptr)
    {
        EpistemicCsvHandle->Flush();
        delete EpistemicCsvHandle;
        EpistemicCsvHandle = nullptr;
        UE_LOG(LogPorceTelemetry, Log, TEXT("PORCE Twin V2 epistemic CSV closed (%lld rows)"), EpistemicCsvRows);
    }
}

void UPorceTelemetryComponent::WriteEpistemicCsv(double NowTs)
{
    if (EpistemicCsvHandle == nullptr)
    {
        return;
    }
    if (EpistemicCsvPeriodS > 0.0f && LastEpistemicCsvTs >= 0.0 && (NowTs - LastEpistemicCsvTs) < EpistemicCsvPeriodS)
    {
        return;
    }
    LastEpistemicCsvTs = NowTs;
    const double UnixS = (FDateTime::UtcNow() - FDateTime(1970, 1, 1)).GetTotalSeconds();
    FString Rows;
    for (const TPair<FString, FPorceTwinEntityState>& Pair : EntityStates)
    {
        const FPorceTwinEntityState& State = Pair.Value;
        const double AgeS = FMath::Max(0.0, NowTs - State.LastSeenTs);
        const bool bOutOfView = IsOutOfViewForState(State);
        const TCHAR* StateName = !State.bStale ? TEXT("LIVE") : (bOutOfView ? TEXT("OOF") : TEXT("IFU"));
        const double BeliefEq5 = ComputeEq5BeliefAsShipped(State, AgeS);
        const double BeliefPiecewise = FMath::Exp(-State.HazardIntegral);
        const double BeliefDisplayed = bPiecewiseBelief ? BeliefPiecewise : BeliefEq5;
        const FString BeliefPiecewiseText = bPiecewiseBelief ? FString::Printf(TEXT("%.6f"), BeliefPiecewise) : FString();
        Rows += FString::Printf(
            TEXT("%.3f,%.6f,%s,%s,%s,%d,%.4f,%d,%d,%d,%d,%s,%.6f,%.6f,%.4f,%.7f,%.7f,%d,%.3f,%.7f,%.7f,%.3f,%.3f,%.3f,%.3f,%d\n"),
            UnixS,
            NowTs,
            *State.EntityId,
            *State.Archetype,
            StateName,
            State.bStale ? 1 : 0,
            AgeS,
            bGroundFrustum ? 1 : 0,
            State.bHasGroundFov ? (State.bGroundFov ? 1 : 0) : -1,
            State.bHasExpectedVisible ? 1 : 0,
            State.bExpectedVisible ? 1 : 0,
            *BeliefPiecewiseText,
            BeliefEq5,
            BeliefDisplayed,
            ComputeHaloRadiusM(State, AgeS, bOutOfView),
            State.LastLatDeg,
            State.LastLonDeg,
            LastUavPose.bValid ? 1 : 0,
            LastUavPose.TimestampS,
            LastUavPose.LatDeg,
            LastUavPose.LonDeg,
            LastUavPose.AltMslM,
            LastUavPose.YawDeg,
            LastUavPose.PitchDeg,
            LastUavPose.RollDeg,
            State.SpawnedActor.IsValid() ? 1 : 0
        );
        ++EpistemicCsvRows;
    }
    if (!Rows.IsEmpty())
    {
        const FTCHARToUTF8 Utf8(*Rows);
        EpistemicCsvHandle->Write(reinterpret_cast<const uint8*>(Utf8.Get()), Utf8.Length());
        EpistemicCsvHandle->Flush();
    }
}
