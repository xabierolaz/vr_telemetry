#pragma once

#include "CoreMinimal.h"
#include "Components/ActorComponent.h"
#include "Interfaces/IHttpRequest.h"
#include "Interfaces/IHttpResponse.h"
#include "PorceTelemetryComponent.generated.h"

class FJsonValue;
class APorceSemanticProxyInstancedBatchActor;
class STextBlock;
class SWidget;
class UStaticMeshComponent;
class UTextRenderComponent;
class IFileHandle;

UENUM(BlueprintType)
enum class EPorceTwinSpawnBackend : uint8
{
    UnrealAssets UMETA(DisplayName="Unreal Assets"),
    SemanticProxy UMETA(DisplayName="SPPA Semantic Proxy"),
    SemanticProxyInstanced UMETA(DisplayName="SPPA HISM Batch")
};

struct FPorceTwinEntityState
{
    FString EntityId;
    FString ClassName;
    FString Source;
    FString SourceSessionId;
    FString ClockDomain;
    FString InformationRole;
    FString FreshnessReason;
    bool bHasSourceSequence = false;
    int64 LastSourceSequence = 0;
    float LastConfidence = 0.0f;
    bool bConfirmed = false;
    bool bFreshnessKnown = false;
    bool bStale = true;
    bool bHasMeasurementAgeS = false;
    double LastMeasurementAgeS = 0.0;
    bool bHasSourceTimestampS = false;
    double LastSourceTimestampS = 0.0;
    bool bHasBrainReceiveTimestampS = false;
    double LastBrainReceiveTimestampS = 0.0;
    bool bHasUncertaintyRadius95M = false;
    double LastUncertaintyRadius95M = 0.0;
    bool bHasExpectedVisible = false;
    bool bExpectedVisible = false;
    bool bHasStaleGrowthRadiusM = false;
    double StaleGrowthRadiusM = 0.0;
    bool bRangeClamped = false;
    bool bHasYawDeg = false;
    float LastYawDeg = 0.0f;
    double LastSeenTs = 0.0;
    FVector SmoothedWorldLocation = FVector::ZeroVector;
    bool bHasSppaDescriptorJson = false;
    FString LastSppaDescriptorJson;
    bool bHasSppaUpdatePacketJson = false;
    FString LastSppaUpdatePacketJson;
    TWeakObjectPtr<AActor> SpawnedActor;
    TSubclassOf<AActor> SpawnedActorClass;
    EPorceTwinSpawnBackend SpawnedBackend = EPorceTwinSpawnBackend::UnrealAssets;
    bool bCesiumBaseHeightInitialized = false;
    double CesiumBaseHeightM = 0.0;
    // Ground-side epistemic state (opt-in: bGroundFrustum / bPiecewiseBelief / EpistemicCsvPath).
    bool bHasLatLon = false;
    double LastLatDeg = 0.0;
    double LastLonDeg = 0.0;
    FString Archetype;
    bool bHasGroundFov = false;
    bool bGroundFov = false;
    double HazardIntegral = 0.0;
    double HazardLastAgeS = -1.0; // < 0: not yet integrated since the last applied measurement
};

// Last UAV pose received by the ground service (root field "uav_pose" of the polled payload).
struct FPorceUavPose
{
    bool bValid = false;
    double TimestampS = 0.0;
    double LatDeg = 0.0;
    double LonDeg = 0.0;
    double AltMslM = 0.0;
    double YawDeg = 0.0;
    double PitchDeg = 0.0;
    double RollDeg = 0.0;
};

UCLASS(ClassGroup=(PORCEV2), meta=(BlueprintSpawnableComponent, DisplayName="PORCE Twin V2 Component"))
class PORCETELEMETRY_API UPorceTelemetryComponent : public UActorComponent
{
    GENERATED_BODY()

public:
    UPorceTelemetryComponent();

    virtual void BeginPlay() override;
    virtual void EndPlay(const EEndPlayReason::Type EndPlayReason) override;
    virtual void TickComponent(float DeltaTime, ELevelTick TickType, FActorComponentTickFunction* ThisTickFunction) override;

    UFUNCTION(BlueprintCallable, Category="PORCE Twin V2")
    void PollNow();

    UFUNCTION(BlueprintCallable, Category="PORCE Twin V2")
    void SendNow();

    UFUNCTION(BlueprintCallable, Category="PORCE Twin V2|Debug")
    bool ApplyObstacleBatchJson(const FString& PayloadJson);

    UFUNCTION(BlueprintCallable, Category="PORCE Twin V2|Debug")
    bool PollNowBlockingForTest(float TimeoutS = 2.0f);

    UFUNCTION(BlueprintCallable, Category="PORCE Twin V2|Debug")
    FString GetFreshnessStateJsonForTest() const;

    /** Eq. (3) camera-frame frustum test exactly as GeoProjector.frustum_visibility_3d (numerical tests). */
    UFUNCTION(BlueprintCallable, Category="PORCE Twin V2|Epistemic")
    static bool EvaluateGroundFrustumForTest(
        double UavLatDeg, double UavLonDeg, double UavAltAglM, double UavYawDeg, double UavPitchDeg, double UavRollDeg,
        double ObsLatDeg, double ObsLonDeg, double ObsHeightM,
        double MountYawDeg, double MountPitchDeg, double MountRollDeg,
        double VFovDeg, double Aspect, double DMinM, double DMaxM, double MarginDeg);

    UFUNCTION(BlueprintCallable, Category="PORCE Twin V2|Spawn")
    void SetSpawnBackend(EPorceTwinSpawnBackend NewBackend);

    UFUNCTION(BlueprintCallable, Category="PORCE Twin V2|Spawn")
    void ToggleSpawnBackend();

    UFUNCTION(BlueprintCallable, Category="PORCE Twin V2|Spawn")
    EPorceTwinSpawnBackend GetSpawnBackend() const;

    UFUNCTION(BlueprintCallable, Category="PORCE Twin V2|Spawn")
    bool IsUsingSemanticProxyBackend() const;

    UFUNCTION(BlueprintCallable, Category="PORCE Twin V2|Spawn")
    bool IsUsingInstancedSemanticProxyBackend() const;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="PORCE Twin V2|Endpoint")
    bool bEnabled = true;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="PORCE Twin V2|Endpoint")
    FString EndpointUrl = TEXT("http://127.0.0.1:8080/api/ui/data");

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="PORCE Twin V2|Endpoint")
    FString AuthToken;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="PORCE Twin V2|Endpoint")
    float PollRateHz = 5.0f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="PORCE Twin V2|Endpoint")
    float RequestTimeoutS = 0.35f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="PORCE Twin V2|Lifecycle")
    float DespawnAfterS = 3.0f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="PORCE Twin V2|Lifecycle")
    float StaleAfterS = 1.0f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="PORCE Twin V2|Lifecycle")
    float ConfirmedConfidenceThreshold = 0.65f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="PORCE Twin V2|Lifecycle")
    float TentativeSmoothingAlpha = 0.20f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="PORCE Twin V2|Lifecycle")
    float ConfirmedSmoothingAlpha = 0.55f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="PORCE Twin V2|Lifecycle")
    bool bHideUnconfirmedActors = false;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="PORCE Twin V2|Lifecycle")
    float ObstacleZOffsetCm = 0.0f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="PORCE Twin V2|Spawn")
    TSubclassOf<AActor> DefaultObstacleActorClass;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="PORCE Twin V2|Spawn")
    TSubclassOf<AActor> BikerActorClass;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="PORCE Twin V2|Spawn")
    TSubclassOf<AActor> CowActorClass;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="PORCE Twin V2|Spawn")
    TSubclassOf<AActor> TowerActorClass;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="PORCE Twin V2|Spawn")
    EPorceTwinSpawnBackend SpawnBackend = EPorceTwinSpawnBackend::UnrealAssets;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="PORCE Twin V2|Spawn")
    TSubclassOf<AActor> SemanticProxyActorClass;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="PORCE Twin V2|Spawn")
    TSubclassOf<APorceSemanticProxyInstancedBatchActor> SemanticProxyInstancedBatchActorClass;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="PORCE Twin V2|Spawn")
    bool bShowSpawnBackendSwitchUI = true;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="PORCE Twin V2|Debug", AdvancedDisplay)
    bool bBenchmarkDisableActorSpawning = false;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="PORCE Twin V2|Frame")
    AActor* OriginActor = nullptr;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="PORCE Twin V2|Frame")
    float CmToMScale = 0.01f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="PORCE Twin V2|Frame")
    float EastFromLocalX = 0.0f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="PORCE Twin V2|Frame")
    float EastFromLocalY = 1.0f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="PORCE Twin V2|Frame")
    float NorthFromLocalX = 1.0f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="PORCE Twin V2|Frame")
    float NorthFromLocalY = 0.0f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="PORCE Twin V2|Geodesy")
    double HomeLatDeg = 0.0; // set to the take-off site (redacted in the public copy)

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="PORCE Twin V2|Geodesy")
    double HomeLonDeg = 0.0; // set to the take-off site (redacted in the public copy)

    // ---------------------------------------------------------------------------------------------
    // Ground-side epistemic contract (all opt-in; the defaults keep the legacy behaviour, in which the
    // OUT_OF_FOV / IN_FRUSTUM decision uses the onboard `expected_visible` flag of the last packet).
    // ---------------------------------------------------------------------------------------------

    /** Evaluate Eq. (3) on the ground with the last received UAV pose (root field "uav_pose") and the camera
     *  calibration below; `expected_visible` is then ignored for the OUT_OF_FOV vs IN_FRUSTUM decision. */
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="PORCE Twin V2|Epistemic")
    bool bGroundFrustum = false;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="PORCE Twin V2|Epistemic")
    double CameraMountYawDeg = 24.0;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="PORCE Twin V2|Epistemic")
    double CameraMountPitchDeg = -31.0;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="PORCE Twin V2|Epistemic")
    double CameraMountRollDeg = 0.0;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="PORCE Twin V2|Epistemic")
    double CameraVFovDeg = 77.0;

    /** Ratio used as in GeoProjector: hfov = 2 atan(tan(vfov/2) * aspect). */
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="PORCE Twin V2|Epistemic")
    double CameraAspect = 0.5625;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="PORCE Twin V2|Epistemic")
    double FrustumMinRangeM = 18.0;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="PORCE Twin V2|Epistemic")
    double FrustumMaxRangeM = 215.0;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="PORCE Twin V2|Epistemic")
    double FrustumMarginDeg = 4.0;

    /** Terrain height (MSL) under the corridor; UAV AGL = alt_msl - TerrainMslM. */
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="PORCE Twin V2|Epistemic")
    double TerrainMslM = 256.4;

    /** Height of each SPPA archetype (packet field "sppa_archetype"); the tested point is at
     *  FrustumTargetHeightFraction of that height (DefaultObjectHeightM if the archetype is unknown). */
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="PORCE Twin V2|Epistemic")
    TMap<FString, double> ArchetypeHeightM;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="PORCE Twin V2|Epistemic")
    double DefaultObjectHeightM = 10.5;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="PORCE Twin V2|Epistemic")
    double FrustumTargetHeightFraction = 0.5;

    /** Belief b = exp(-int lambda(sigma(s)) ds) accumulated per entity (continuous across state changes)
     *  instead of lambda(current state) times the whole post-tau_s age. tau_s = StaleAfterS. */
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="PORCE Twin V2|Epistemic")
    bool bPiecewiseBelief = false;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="PORCE Twin V2|Epistemic")
    double LambdaLive = 0.08;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="PORCE Twin V2|Epistemic")
    double LambdaOutOfFov = 0.017;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="PORCE Twin V2|Epistemic")
    double LambdaInFrustumUnconfirmed = 0.37;

    /** If non-empty, one CSV row per entity and logged tick is written to this file. */
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="PORCE Twin V2|Epistemic")
    FString EpistemicCsvPath;

    /** Minimum period between logged ticks (0 = every component tick). */
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="PORCE Twin V2|Epistemic")
    float EpistemicCsvPeriodS = 0.0f;

private:
    double LastPollTs = 0.0;
    double LastRequestStartTs = 0.0;
    bool bRequestInFlight = false;
    bool bLastPollSucceededForTest = false;
    TMap<FString, FPorceTwinEntityState> EntityStates;
    FPorceUavPose LastUavPose;
    IFileHandle* EpistemicCsvHandle = nullptr;
    double LastEpistemicCsvTs = -1.0;
    int64 EpistemicCsvRows = 0;
    TWeakObjectPtr<APorceSemanticProxyInstancedBatchActor> InstancedBatchActor;

    bool IsTwinConsumerEnabled() const;
    double ResolvePollPeriodS() const;
    FString ResolveToken() const;
    bool TryNEDToWorldCm(double NorthM, double EastM, double UpM, FVector& OutWorldCm) const;
    bool TryLatLonToWorldCm(double LatDeg, double LonDeg, FVector& OutWorldCm) const;
    TSubclassOf<AActor> ResolveActorClassForType(const FString& RawType) const;
    TSubclassOf<AActor> ResolveActorClassForState(const FPorceTwinEntityState& State) const;
    void StartPollRequest(double NowTs);
    void OnPollResponse(FHttpRequestPtr Request, FHttpResponsePtr Response, bool bConnectedSuccessfully);
    void ApplyObstacleBatch(
        const TArray<TSharedPtr<FJsonValue>>& Obstacles,
        double NowTs,
        double ConservativeTransitAgeS = 0.0
    );
    void UpsertObstacle(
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
    );
    void PruneStaleEntities(double NowTs);
    void ParseUavPose(const TSharedPtr<FJsonObject>& Root);
    void UpdateGroundFov(FPorceTwinEntityState& State) const;
    bool IsOutOfViewForState(const FPorceTwinEntityState& State) const;
    double ComputeHaloRadiusM(const FPorceTwinEntityState& State, double AgeS, bool bOutOfView) const;
    void UpdatePiecewiseBelief(FPorceTwinEntityState& State, double NowTs);
    double ComputeEq5BeliefAsShipped(const FPorceTwinEntityState& State, double AgeS) const;
    float ResolveBeliefOverride(const FPorceTwinEntityState& State) const;
    void OpenEpistemicCsv();
    void CloseEpistemicCsv();
    void WriteEpistemicCsv(double NowTs);
    void ApplyGenericDemotionVisual(FPorceTwinEntityState& State, double NowTs);
    void ResetGenericDemotionVisuals();
    void DestroyAllSpawnedActors();
    void DestroySpawnedActorForState(FPorceTwinEntityState& State);
    void DestroyInstancedBatchActor();
    AActor* SpawnActorForState(FPorceTwinEntityState& State);
    void ConfigureSpawnedActor(FPorceTwinEntityState& State);
    APorceSemanticProxyInstancedBatchActor* EnsureInstancedBatchActor();
    void ApplyInstancedBatchFromStates();
    void RebuildSpawnedActorsForCurrentBackend();
    void ApplyConfiguredSpawnBackendFromEnvironment();
    void InstallSpawnBackendSwitchUI();
    void RemoveSpawnBackendSwitchUI();
    FText GetSpawnBackendSwitchText() const;

    TSharedPtr<SWidget> SpawnBackendSwitchWidget;
    TSharedPtr<STextBlock> SpawnBackendSwitchText;

    struct FGenericDemotionVisualState
    {
        TArray<TTuple<TWeakObjectPtr<UStaticMeshComponent>, int32, FLinearColor>> SavedSlotColors;
        TWeakObjectPtr<UTextRenderComponent> AnnotationComponent;
        TWeakObjectPtr<UStaticMeshComponent> SphereComponent;
        bool bTintApplied = false;
    };
    TMap<FString, FGenericDemotionVisualState> GenericDemotionVisuals;
};
