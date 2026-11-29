using System;
using System.Collections.Generic;
using UnityEngine;

namespace UnityStandardAssets.Vehicles.Car
{
    /// <summary>
    /// Represents a single kinematic vehicle pose along the generated Hybrid A* guiding path.
    /// Stores the car's world position, orientation, driving direction (forward vs. reverse),
    /// and front-wheel steering angle (in degrees).
    /// </summary>
    [Serializable]
    public struct HybridPathWaypoint
    {
        public Vector3 position;
        public Quaternion rotation;
        public float yaw;
        public bool isReverse;
        public float steeringAngle;

        public HybridPathWaypoint(Vector3 position, Quaternion rotation, float yaw, bool isReverse, float steeringAngle)
        {
            this.position = position;
            this.rotation = rotation;
            this.yaw = yaw;
            this.isReverse = isReverse;
            this.steeringAngle = steeringAngle;
        }
    }

    /// <summary>
    /// Hybrid A* (Hybrid A Star) path generator component for the ego vehicle.
    /// Serves strictly to generate a collision-free kinematic path for GUIDING the ego vehicle
    /// into the parking area via observation coordinates, with Unity Editor visualization of
    /// car poses, 4 wheel positions/steering angles, and forward/reverse color notation.
    /// Produces zero scene Renderers or Colliders so the 3D LiDAR camera sensor never detects the path.
    /// </summary>
    public class HybridAStarPlanner : MonoBehaviour
    {
        [Header("Grid & Search Settings")]
        [Tooltip("Spatial resolution of the 2D (X, Z) closed-set grid in meters.")]
        public float xyResolution = 0.4f;

        [Tooltip("Angular resolution of the heading closed-set grid in degrees.")]
        public float yawResolution = 10.0f;

        [Tooltip("Arc length traveled per kinematic motion primitive step in meters.")]
        public float stepSize = 1.0f;

        [Tooltip("Number of sub-steps used to integrate the bicycle kinematic arc per motion primitive.")]
        [Range(1, 10)]
        public int integrationSubSteps = 4;

        [Tooltip("Maximum number of Hybrid A* node expansions before returning the best guiding path.")]
        public int maxIterations = 5000;

        [Header("Cost Penalties")]
        [Tooltip("Multiplicative step cost penalty when driving in reverse.")]
        public float reversePenalty = 1.35f;

        [Tooltip("Additive penalty when switching gear between forward and reverse (cusp point).")]
        public float gearSwitchPenalty = 2.0f;

        [Tooltip("Penalty proportional to normalized steering angle magnitude.")]
        public float steerPenalty = 0.25f;

        [Tooltip("Penalty proportional to steering angle change between consecutive steps.")]
        public float steerChangePenalty = 0.35f;

        [Tooltip("Weight applied to heading alignment error in the heuristic function.")]
        public float headingPenaltyWeight = 1.5f;

        [Header("Goal Tolerances")]
        [Tooltip("Euclidean distance tolerance (in meters) to consider the goal position reached.")]
        public float goalDistanceTolerance = 0.85f;

        [Tooltip("Heading angle tolerance (in degrees) to consider the goal orientation reached.")]
        public float goalAngleTolerance = 15.0f;

        [Tooltip("Allow matching either 0° (head-in) or 180° (back-in) relative to target forward vector (used in 90-degree parking).")]
        public bool allowBidirectionalGoalHeading = false;

        [Header("Vehicle Footprint & Collision Filtering")]
        [Tooltip("Ego vehicle body width in meters (auto-synchronized with ego BoxCollider).")]
        public float carWidth = 1.64f;

        [Tooltip("Ego vehicle body length in meters (auto-synchronized with ego BoxCollider).")]
        public float carLength = 3.96f;

        [Tooltip("Ego vehicle body height in meters for wireframe visualization.")]
        public float carHeight = 1.25f;

        [Tooltip("Safety clearance margin around the vehicle footprint during path planning (in meters).")]
        public float safetyMargin = 0.06f;

        [Tooltip("Height above the vehicle base below which flat colliders (e.g., road asphalt/Plane) are ignored as ground.")]
        public float groundClearanceHeight = 0.08f;

        [Header("Door-Opening Clearance & Neighbor Centering")]
        [Tooltip("Minimum physical side-to-side lateral clearance (in meters) required so neither the ego vehicle nor an adjacent car blocks door opening.")]
        public float minDoorOpenClearance = 0.55f;

        [Tooltip("Comfortable real-world side-to-side lateral clearance (in meters) allowing both ego and neighboring car owners to open their doors comfortably.")]
        public float comfortableDoorOpenClearance = 0.75f;

        [Tooltip("Soft cost penalty weight applied during Hybrid A* expansion when a pose encroaches into the comfortable door-opening zone of the ego or neighboring car.")]
        public float doorClearancePenaltyWeight = 1.25f;

        [Tooltip("Maximum lateral offset (in meters) from the door-centered goal pose allowed when terminating Hybrid A* search.")]
        public float goalLateralDoorTolerance = 0.30f;

        [Tooltip("Visualize the left and right door-opening clearance zones at the planned goal pose in the Unity Editor.")]
        public bool visualizeDoorClearanceZones = true;

        [Header("Waypoint Guidance Progression")]
        [Tooltip("Distance threshold (in meters) at which the active guiding waypoint advances to the next waypoint along the path.")]
        public float waypointReachThreshold = 1.5f;

        [Header("Unity Editor Visualization (Invisible to LiDAR)")]
        [Tooltip("Draw the generated Hybrid A* path, car footprints, and wheel positions in the Unity Editor Scene/Game view.")]
        public bool visualizePathInEditor = true;

        [Tooltip("Draw the full car body wireframe at poses along the path.")]
        public bool visualizeCarPoses = true;

        [Tooltip("Draw all 4 wheels (including front-wheel steering angles) at each visualized car pose.")]
        public bool visualizeWheelPositions = true;

        [Tooltip("Step interval for drawing full car & wheel poses along the path (1 = draw at every path waypoint).")]
        [Range(1, 5)]
        public int poseVisualizationInterval = 1;

        [Tooltip("Color notation for Forward motion along the path.")]
        public Color forwardPathColor = new Color(0.10f, 0.95f, 0.35f, 0.95f);

        [Tooltip("Color notation for Reverse motion along the path.")]
        public Color reversePathColor = new Color(1.00f, 0.30f, 0.20f, 0.95f);

        [Tooltip("Color notation for the car body wireframe when moving Forward.")]
        public Color forwardCarBodyColor = new Color(0.10f, 0.90f, 0.45f, 0.55f);

        [Tooltip("Color notation for the car body wireframe when moving in Reverse.")]
        public Color reverseCarBodyColor = new Color(1.00f, 0.38f, 0.22f, 0.55f);

        [Tooltip("Color notation for the 4 wheels when moving Forward.")]
        public Color forwardWheelColor = new Color(0.05f, 1.00f, 0.85f, 0.90f);

        [Tooltip("Color notation for the 4 wheels when moving in Reverse.")]
        public Color reverseWheelColor = new Color(1.00f, 0.65f, 0.10f, 0.90f);

        [Tooltip("Highlight color for the currently active guiding waypoint sent to observations.")]
        public Color activeWaypointColor = new Color(1.00f, 0.92f, 0.15f, 1.00f);

        private CarController carController;
        private Vector3 bodyCenterLocalOffset = new Vector3(0f, 0.63f, 0.125f);
        private Vector3[] wheelLocalOffsets = new Vector3[4]
        {
            new Vector3( 0.7407f, 0.3197f,  1.5165f), // [0] Front Right
            new Vector3(-0.7407f, 0.3197f,  1.5165f), // [1] Front Left
            new Vector3( 0.7407f, 0.3197f, -1.0206f), // [2] Rear Right
            new Vector3(-0.7407f, 0.3197f, -1.0206f)  // [3] Rear Left
        };
        private float wheelRadius = 0.31f;
        private float wheelWidth = 0.22f;

        private readonly List<HybridPathWaypoint> currentPath = new List<HybridPathWaypoint>();
        private int currentWaypointIndex = 0;
        private readonly Collider[] overlapBuffer = new Collider[64];

        /// <summary>
        /// Number of floats added to the ML-Agents VectorSensor for guiding the ego vehicle:
        /// 2 floats representing the active path coordinate (local X, local Z) in the ego vehicle's frame.
        /// </summary>
        public int ObservationSize => 2;

        /// <summary>
        /// Read-only access to the generated Hybrid A* path waypoints (car position, rotation, wheel steer, and forward/reverse state).
        /// </summary>
        public IReadOnlyList<HybridPathWaypoint> CurrentPath => currentPath;

        /// <summary>
        /// Index of the active guiding waypoint along <see cref="CurrentPath"/>.
        /// </summary>
        public int CurrentWaypointIndex => currentWaypointIndex;

        /// <summary>
        /// True if a valid guiding path currently exists.
        /// </summary>
        public bool HasValidPath => currentPath != null && currentPath.Count > 0;

        private class SearchNode
        {
            public float x;
            public float z;
            public float yaw;
            public int gridX;
            public int gridZ;
            public int gridYaw;
            public bool isReverse;
            public float steerAngle;
            public float gCost;
            public float hCost;
            public float fCost => gCost + hCost;
            public SearchNode parent;
        }

        private class SearchNodeMinHeap
        {
            private readonly List<SearchNode> items = new List<SearchNode>(256);

            public int Count => items.Count;

            public void Clear() => items.Clear();

            public void Push(SearchNode node)
            {
                items.Add(node);
                int i = items.Count - 1;
                while (i > 0)
                {
                    int parentIdx = (i - 1) >> 1;
                    if (items[i].fCost >= items[parentIdx].fCost)
                    {
                        break;
                    }
                    SearchNode tmp = items[i];
                    items[i] = items[parentIdx];
                    items[parentIdx] = tmp;
                    i = parentIdx;
                }
            }

            public SearchNode Pop()
            {
                SearchNode root = items[0];
                int lastIdx = items.Count - 1;
                items[0] = items[lastIdx];
                items.RemoveAt(lastIdx);

                int count = items.Count;
                int i = 0;
                while (true)
                {
                    int left = (i << 1) + 1;
                    int right = left + 1;
                    int smallest = i;

                    if (left < count && items[left].fCost < items[smallest].fCost)
                    {
                        smallest = left;
                    }
                    if (right < count && items[right].fCost < items[smallest].fCost)
                    {
                        smallest = right;
                    }
                    if (smallest == i)
                    {
                        break;
                    }

                    SearchNode tmp = items[i];
                    items[i] = items[smallest];
                    items[smallest] = tmp;
                    i = smallest;
                }

                return root;
            }
        }

        private readonly SearchNodeMinHeap openSet = new SearchNodeMinHeap();
        private readonly Dictionary<long, float> closedCostMap = new Dictionary<long, float>(2048);

        private void Awake()
        {
            InitializeVehicleGeometry();
        }

        /// <summary>
        /// Synchronizes vehicle dimensions, wheelbase, max steering angle, and 4-wheel local offsets
        /// from the ego vehicle's <see cref="CarController"/> and <see cref="BoxCollider"/>.
        /// </summary>
        public void InitializeVehicleGeometry(CarController controllerOverride = null)
        {
            if (controllerOverride != null)
            {
                carController = controllerOverride;
            }
            else if (carController == null)
            {
                carController = GetComponent<CarController>();
            }

            // Read actual wheel local positions & radius from WheelColliders if available
            if (carController != null && carController.WheelColliders != null && carController.WheelColliders.Length >= 4)
            {
                WheelCollider[] wcs = carController.WheelColliders;
                for (int i = 0; i < 4; i++)
                {
                    if (wcs[i] != null)
                    {
                        wheelLocalOffsets[i] = transform.InverseTransformPoint(wcs[i].transform.position);
                        if (wcs[i].radius > 0.05f)
                        {
                            wheelRadius = wcs[i].radius;
                        }
                    }
                }
            }

            // Read body collider dimensions & center offset
            BoxCollider[] egoBoxes = GetComponentsInChildren<BoxCollider>(true);
            foreach (BoxCollider col in egoBoxes)
            {
                if (col != null && !col.isTrigger && col.size.z > 0.02f && col.size.z < 0.2f)
                {
                    Vector3 lossy = col.transform.lossyScale;
                    float wx = Mathf.Abs(col.size.x * lossy.x);
                    float wy = Mathf.Abs(col.size.y * lossy.y);
                    float wz = Mathf.Abs(col.size.z * lossy.z);
                    if (wx > 0.8f && wz > 2.0f)
                    {
                        carWidth = wx;
                        carLength = wz;
                        carHeight = Mathf.Max(wy, 1.15f);
                        Vector3 worldCenter = col.transform.TransformPoint(col.center);
                        bodyCenterLocalOffset = transform.InverseTransformPoint(worldCenter);
                        break;
                    }
                }
            }
        }

        /// <summary>
        /// Generates a Hybrid A* guiding trajectory from <paramref name="startPos"/> / <paramref name="startRot"/>
        /// to <paramref name="goalPos"/> / <paramref name="goalRot"/>.
        /// Returns the list of <see cref="HybridPathWaypoint"/> poses along the planned trajectory.
        /// </summary>
        public List<HybridPathWaypoint> GeneratePath(Vector3 startPos, Quaternion startRot, Vector3 goalPos, Quaternion goalRot)
        {
            InitializeVehicleGeometry();

            currentPath.Clear();
            currentWaypointIndex = 0;

            float wheelBase = carController != null ? carController.WheelBase : 2.537f;
            float maxSteer = carController != null ? carController.MaxSteeringAngle : 40f;
            float groundY = startPos.y;

            openSet.Clear();
            closedCostMap.Clear();

            float startYaw = NormalizeAngle360(startRot.eulerAngles.y);
            float goalYaw = NormalizeAngle360(goalRot.eulerAngles.y);

            // Center and adjust the planned goal pose relative to neighboring parked cars
            // so neither the ego vehicle nor adjacent vehicles have their doors blocked when parked.
            goalPos = AdjustGoalForDoorClearance(goalPos, goalRot, groundY);

            SearchNode startNode = CreateSearchNode(
                startPos.x,
                startPos.z,
                startYaw,
                isReverse: false,
                steerAngle: 0f,
                gCost: 0f,
                goalX: goalPos.x,
                goalZ: goalPos.z,
                goalYaw: goalYaw,
                parent: null
            );

            openSet.Push(startNode);

            // 5 steering angles: hard-left, half-left, straight, half-right, hard-right
            float[] steerInputs = new float[]
            {
                -maxSteer,
                -0.5f * maxSteer,
                0f,
                0.5f * maxSteer,
                maxSteer
            };
            int[] directions = new int[] { 1, -1 }; // +1 = Forward, -1 = Reverse

            SearchNode bestFallbackNode = startNode;
            float bestFallbackHeuristic = startNode.hCost;

            int iterations = 0;
            int subSteps = Mathf.Max(1, integrationSubSteps);
            float subStepDist = stepSize / subSteps;

            while (openSet.Count > 0 && iterations < maxIterations)
            {
                iterations++;
                SearchNode current = openSet.Pop();

                if (current.hCost < bestFallbackHeuristic)
                {
                    bestFallbackHeuristic = current.hCost;
                    bestFallbackNode = current;
                }

                if (IsGoalReached(current, goalPos.x, goalPos.z, goalYaw))
                {
                    ReconstructWaypoints(current, groundY, goalPos, goalRot, appendExactGoal: true);
                    UpdateWaypointProgression(startPos);
                    return currentPath;
                }

                long stateKey = PackGridKey(current.gridX, current.gridZ, current.gridYaw, current.isReverse);
                if (closedCostMap.TryGetValue(stateKey, out float existingCost) && existingCost <= current.gCost)
                {
                    continue;
                }
                closedCostMap[stateKey] = current.gCost;

                for (int dIdx = 0; dIdx < directions.Length; dIdx++)
                {
                    int dir = directions[dIdx];
                    bool isReversing = dir < 0;

                    for (int sIdx = 0; sIdx < steerInputs.Length; sIdx++)
                    {
                        float steerDeg = steerInputs[sIdx];
                        float steerRad = steerDeg * Mathf.Deg2Rad;
                        float tanSteerOverWheelBase = Mathf.Tan(steerRad) / wheelBase;

                        float simX = current.x;
                        float simZ = current.z;
                        float simYawRad = current.yaw * Mathf.Deg2Rad;
                        bool collisionAlongArc = false;

                        for (int step = 1; step <= subSteps; step++)
                        {
                            float signedDist = subStepDist * dir;
                            simX += signedDist * Mathf.Sin(simYawRad);
                            simZ += signedDist * Mathf.Cos(simYawRad);
                            simYawRad += signedDist * tanSteerOverWheelBase;

                            // Check collision at midpoint and endpoint of the motion primitive
                            if (step == subSteps || step == (subSteps >> 1))
                            {
                                float checkYawDeg = NormalizeAngle360(simYawRad * Mathf.Rad2Deg);
                                if (IsCollision(new Vector3(simX, groundY, simZ), checkYawDeg))
                                {
                                    collisionAlongArc = true;
                                    break;
                                }
                            }
                        }

                        if (collisionAlongArc)
                        {
                            continue;
                        }

                        float nextYawDeg = NormalizeAngle360(simYawRad * Mathf.Rad2Deg);

                        // Compute step cost
                        float stepCost = stepSize * (isReversing ? reversePenalty : 1.0f);
                        if (current.parent != null && current.isReverse != isReversing)
                        {
                            stepCost += gearSwitchPenalty;
                        }

                        stepCost += steerPenalty * (Mathf.Abs(steerDeg) / maxSteer);
                        if (current.parent != null)
                        {
                            stepCost += steerChangePenalty * (Mathf.Abs(steerDeg - current.steerAngle) / maxSteer);
                        }

                        if (doorClearancePenaltyWeight > 0f)
                        {
                            stepCost += ComputeDoorClearanceStepPenalty(new Vector3(simX, groundY, simZ), nextYawDeg);
                        }

                        float newGCost = current.gCost + stepCost;
                        SearchNode child = CreateSearchNode(
                            simX,
                            simZ,
                            nextYawDeg,
                            isReversing,
                            steerDeg,
                            newGCost,
                            goalPos.x,
                            goalPos.z,
                            goalYaw,
                            current
                        );

                        long childKey = PackGridKey(child.gridX, child.gridZ, child.gridYaw, child.isReverse);
                        if (closedCostMap.TryGetValue(childKey, out float prevBestG) && prevBestG <= newGCost)
                        {
                            continue;
                        }

                        openSet.Push(child);
                    }
                }
            }

            // If maxIterations was reached before exact goal tolerance, reconstruct the closest guiding path
            // and append the goal pose so the ego vehicle always has a continuous guiding path into the parking bay.
            ReconstructWaypoints(bestFallbackNode, groundY, goalPos, goalRot, appendExactGoal: true);
            UpdateWaypointProgression(startPos);
            return currentPath;
        }

        /// <summary>
        /// Advances <see cref="CurrentWaypointIndex"/> as the ego vehicle approaches waypoints along the path.
        /// Never advances past the final goal waypoint (<c>CurrentPath.Count - 1</c>).
        /// </summary>
        public void UpdateWaypointProgression(Vector3 egoWorldPosition)
        {
            if (currentPath == null || currentPath.Count == 0)
            {
                currentWaypointIndex = 0;
                return;
            }

            if (currentWaypointIndex < 0)
            {
                currentWaypointIndex = 0;
            }
            if (currentWaypointIndex >= currentPath.Count)
            {
                currentWaypointIndex = currentPath.Count - 1;
            }

            float threshold = Mathf.Max(0.25f, waypointReachThreshold);

            // Advance through waypoints within reach threshold until the final goal waypoint
            while (currentWaypointIndex < currentPath.Count - 1)
            {
                Vector3 wp = currentPath[currentWaypointIndex].position;
                float planarDist = Vector2.Distance(
                    new Vector2(egoWorldPosition.x, egoWorldPosition.z),
                    new Vector2(wp.x, wp.z)
                );

                if (planarDist < threshold)
                {
                    currentWaypointIndex++;
                }
                else
                {
                    break;
                }
            }
        }

        /// <summary>
        /// Updates waypoint progression and returns the active guiding waypoint coordinate
        /// transformed into the ego vehicle's local coordinate frame <c>(localTarget.x, localTarget.z)</c>.
        /// </summary>
        public Vector2 GetGuidingCoordinateLocal(Transform egoTransform)
        {
            if (egoTransform == null || currentPath == null || currentPath.Count == 0)
            {
                return Vector2.zero;
            }

            UpdateWaypointProgression(egoTransform.position);

            int idx = Mathf.Clamp(currentWaypointIndex, 0, currentPath.Count - 1);
            Vector3 worldWaypoint = currentPath[idx].position;
            Vector3 localTarget = egoTransform.InverseTransformPoint(worldWaypoint);
            return new Vector2(localTarget.x, localTarget.z);
        }

        private SearchNode CreateSearchNode(
            float x,
            float z,
            float yaw,
            bool isReverse,
            float steerAngle,
            float gCost,
            float goalX,
            float goalZ,
            float goalYaw,
            SearchNode parent)
        {
            int gx = Mathf.RoundToInt(x / Mathf.Max(0.05f, xyResolution));
            int gz = Mathf.RoundToInt(z / Mathf.Max(0.05f, xyResolution));
            int gyaw = Mathf.RoundToInt(NormalizeAngle360(yaw) / Mathf.Max(1f, yawResolution));

            float hCost = ComputeHeuristic(x, z, yaw, goalX, goalZ, goalYaw);

            return new SearchNode
            {
                x = x,
                z = z,
                yaw = yaw,
                gridX = gx,
                gridZ = gz,
                gridYaw = gyaw,
                isReverse = isReverse,
                steerAngle = steerAngle,
                gCost = gCost,
                hCost = hCost,
                parent = parent
            };
        }

        private float ComputeHeuristic(float x, float z, float yaw, float goalX, float goalZ, float goalYaw)
        {
            float dx = goalX - x;
            float dz = goalZ - z;
            float dist = Mathf.Sqrt(dx * dx + dz * dz);

            float angleDiff = Mathf.Abs(Mathf.DeltaAngle(yaw, goalYaw));
            if (allowBidirectionalGoalHeading)
            {
                float reverseGoalDiff = Mathf.Abs(Mathf.DeltaAngle(yaw, goalYaw + 180f));
                angleDiff = Mathf.Min(angleDiff, reverseGoalDiff);
            }

            return dist + (angleDiff * Mathf.Deg2Rad * headingPenaltyWeight);
        }

        private bool IsGoalReached(SearchNode node, float goalX, float goalZ, float goalYaw)
        {
            float dx = goalX - node.x;
            float dz = goalZ - node.z;
            float dist = Mathf.Sqrt(dx * dx + dz * dz);
            if (dist > goalDistanceTolerance)
            {
                return false;
            }

            float angleDiff = Mathf.Abs(Mathf.DeltaAngle(node.yaw, goalYaw));
            if (allowBidirectionalGoalHeading)
            {
                float reverseGoalDiff = Mathf.Abs(Mathf.DeltaAngle(node.yaw, goalYaw + 180f));
                angleDiff = Mathf.Min(angleDiff, reverseGoalDiff);
            }

            if (angleDiff > goalAngleTolerance)
            {
                return false;
            }

            // Enforce lateral alignment and door-opening clearance at the goal so Hybrid A*
            // does not terminate early on an off-center pose that blocks ego or neighbor doors.
            Quaternion goalRot = Quaternion.Euler(0f, goalYaw, 0f);
            Vector3 goalRight = goalRot * Vector3.right;
            float lateralError = Mathf.Abs(dx * goalRight.x + dz * goalRight.z);
            float maxLateralError = Mathf.Min(Mathf.Max(0.15f, goalLateralDoorTolerance), goalDistanceTolerance);
            if (lateralError > maxLateralError)
            {
                return false;
            }

            Quaternion nodeRot = Quaternion.Euler(0f, node.yaw, 0f);
            Vector3 nodePos = new Vector3(node.x, transform.position.y, node.z);
            float minClearance = EvaluateDoorOpeningClearance(
                nodePos,
                nodeRot,
                out float leftClearance,
                out float rightClearance,
                out _,
                out _);

            if (minClearance < minDoorOpenClearance)
            {
                // Only reject if the bay is actually wide enough to achieve minDoorOpenClearance
                float totalLateralClearance = leftClearance + rightClearance;
                if (totalLateralClearance >= 2f * minDoorOpenClearance)
                {
                    return false;
                }
            }

            return true;
        }

        /// <summary>
        /// Evaluates the body-to-body lateral door-opening clearance (in meters) between the ego vehicle
        /// at (<paramref name="carBasePos"/>, <paramref name="carRot"/>) and neighboring parked vehicles ("Car").
        /// Checks both the ego vehicle's left/right doors and adjacent vehicles' left/right doors.
        /// Returns the minimum effective door-opening clearance across all active side-by-side doors.
        /// </summary>
        public float EvaluateDoorOpeningClearance(
            Vector3 carBasePos,
            Quaternion carRot,
            out float leftDoorClearance,
            out float rightDoorClearance,
            out float minNeighborDoorClearance,
            out float lateralAsymmetry)
        {
            const float maxSearchRadius = 7.5f;
            leftDoorClearance = maxSearchRadius;
            rightDoorClearance = maxSearchRadius;
            minNeighborDoorClearance = maxSearchRadius;
            lateralAsymmetry = 0f;

            Vector3 egoCenter = carBasePos + carRot * new Vector3(bodyCenterLocalOffset.x, Mathf.Max(0.65f, bodyCenterLocalOffset.y), bodyCenterLocalOffset.z);
            Vector3 egoFwd = carRot * Vector3.forward;
            Vector3 egoRight = carRot * Vector3.right;
            float egoHalfW = carWidth * 0.5f;
            float egoHalfL = carLength * 0.5f;

            Transform envRoot = transform.parent != null ? transform.parent : transform.root;
            int hitCount = Physics.OverlapSphereNonAlloc(egoCenter, maxSearchRadius, overlapBuffer, ~0, QueryTriggerInteraction.Ignore);

            bool hasLeftNeighbor = false;
            bool hasRightNeighbor = false;

            for (int i = 0; i < hitCount; i++)
            {
                Collider col = overlapBuffer[i];
                if (col == null || col.isTrigger || col.transform.IsChildOf(transform))
                {
                    continue;
                }

                if (envRoot != null && envRoot != transform && !col.transform.IsChildOf(envRoot))
                {
                    continue;
                }

                bool isObstacleCar = col.CompareTag("Car") ||
                                     (col.transform.parent != null && col.transform.parent.CompareTag("Car"));
                if (!isObstacleCar)
                {
                    continue;
                }

                if (!TryGetCarColliderFootprint(col, out Vector3 nCenter, out Vector3 nFwd, out Vector3 nRight, out float nHalfW, out float nHalfL))
                {
                    continue;
                }

                Vector3 delta = nCenter - egoCenter;
                delta.y = 0f;

                // 1. Check clearance in the ego vehicle's lateral/longitudinal frame (ego doors opening toward neighbor)
                float projLongEgo = Vector3.Dot(delta, egoFwd);
                float projLatEgo = Vector3.Dot(delta, egoRight);
                float nHalfWInEgo = nHalfW * Mathf.Abs(Vector3.Dot(nRight, egoRight)) + nHalfL * Mathf.Abs(Vector3.Dot(nFwd, egoRight));
                float nHalfLInEgo = nHalfW * Mathf.Abs(Vector3.Dot(nRight, egoFwd)) + nHalfL * Mathf.Abs(Vector3.Dot(nFwd, egoFwd));

                // Side-by-side longitudinal overlap where opening the ego car's door can hit the neighbor car
                if (Mathf.Abs(projLongEgo) < (egoHalfL + nHalfLInEgo - 0.25f))
                {
                    float sideGap = Mathf.Abs(projLatEgo) - (egoHalfW + nHalfWInEgo);
                    if (projLatEgo < 0f)
                    {
                        if (sideGap < leftDoorClearance)
                        {
                            leftDoorClearance = sideGap;
                            hasLeftNeighbor = true;
                        }
                    }
                    else
                    {
                        if (sideGap < rightDoorClearance)
                        {
                            rightDoorClearance = sideGap;
                            hasRightNeighbor = true;
                        }
                    }
                }

                // 2. Check clearance in the neighboring car's lateral/longitudinal frame (neighbor's doors opening toward ego car)
                float projLongNeighbor = Vector3.Dot(-delta, nFwd);
                float projLatNeighbor = Vector3.Dot(-delta, nRight);
                float egoHalfWInNeighbor = egoHalfW * Mathf.Abs(Vector3.Dot(egoRight, nRight)) + egoHalfL * Mathf.Abs(Vector3.Dot(egoFwd, nRight));
                float egoHalfLInNeighbor = egoHalfW * Mathf.Abs(Vector3.Dot(egoRight, nFwd)) + egoHalfL * Mathf.Abs(Vector3.Dot(egoFwd, nFwd));

                if (Mathf.Abs(projLongNeighbor) < (nHalfL + egoHalfLInNeighbor - 0.25f))
                {
                    float neighborDoorGap = Mathf.Abs(projLatNeighbor) - (nHalfW + egoHalfWInNeighbor);
                    if (neighborDoorGap < minNeighborDoorClearance)
                    {
                        minNeighborDoorClearance = neighborDoorGap;
                    }
                }
            }

            if (hasLeftNeighbor && hasRightNeighbor)
            {
                lateralAsymmetry = Mathf.Abs(rightDoorClearance - leftDoorClearance);
            }
            else if (hasLeftNeighbor && leftDoorClearance < comfortableDoorOpenClearance)
            {
                lateralAsymmetry = comfortableDoorOpenClearance - leftDoorClearance;
            }
            else if (hasRightNeighbor && rightDoorClearance < comfortableDoorOpenClearance)
            {
                lateralAsymmetry = comfortableDoorOpenClearance - rightDoorClearance;
            }

            float minEgoDoorClearance = Mathf.Min(leftDoorClearance, rightDoorClearance);
            return Mathf.Min(minEgoDoorClearance, minNeighborDoorClearance);
        }

        private Vector3 AdjustGoalForDoorClearance(Vector3 rawGoalPos, Quaternion goalRot, float groundY)
        {
            Vector3 candidateGoal = new Vector3(rawGoalPos.x, groundY, rawGoalPos.z);
            float goalYaw = NormalizeAngle360(goalRot.eulerAngles.y);
            Quaternion alignedRot = Quaternion.Euler(0f, goalYaw, 0f);

            EvaluateDoorOpeningClearance(
                candidateGoal,
                alignedRot,
                out float leftClearance,
                out float rightClearance,
                out _,
                out _);

            Vector3 goalRight = alignedRot * Vector3.right;
            float lateralShift = 0f;

            bool hasLeft = leftClearance < 5.0f;
            bool hasRight = rightClearance < 5.0f;

            if (hasLeft && hasRight)
            {
                // Center symmetrically between left and right neighboring cars to maximize door-opening clearance on both sides
                lateralShift = 0.5f * (rightClearance - leftClearance);
                lateralShift = Mathf.Clamp(lateralShift, -0.65f, 0.65f);
            }
            else if (hasLeft && leftClearance < comfortableDoorOpenClearance)
            {
                lateralShift = Mathf.Clamp(comfortableDoorOpenClearance - leftClearance, 0f, 0.65f);
            }
            else if (hasRight && rightClearance < comfortableDoorOpenClearance)
            {
                lateralShift = -Mathf.Clamp(comfortableDoorOpenClearance - rightClearance, 0f, 0.65f);
            }

            if (Mathf.Abs(lateralShift) > 0.01f)
            {
                Vector3 shiftedGoal = candidateGoal + goalRight * lateralShift;
                if (!IsCollision(shiftedGoal, goalYaw))
                {
                    candidateGoal = shiftedGoal;
                }
            }

            return new Vector3(candidateGoal.x, rawGoalPos.y, candidateGoal.z);
        }

        private float ComputeDoorClearanceStepPenalty(Vector3 carBasePos, float yawDeg)
        {
            Quaternion rot = Quaternion.Euler(0f, yawDeg, 0f);
            float minClearance = EvaluateDoorOpeningClearance(
                carBasePos,
                rot,
                out float leftClearance,
                out float rightClearance,
                out _,
                out _);

            float targetClearance = Mathf.Max(0.2f, comfortableDoorOpenClearance);
            float penalty = 0f;

            if (minClearance < targetClearance)
            {
                float deficitRatio = Mathf.Clamp01((targetClearance - minClearance) / targetClearance);
                penalty += stepSize * doorClearancePenaltyWeight * deficitRatio * deficitRatio;

                // Extra penalty if below hard minimum door-opening clearance
                if (minClearance < minDoorOpenClearance)
                {
                    float blockRatio = Mathf.Clamp01((minDoorOpenClearance - minClearance) / Mathf.Max(0.1f, minDoorOpenClearance));
                    penalty += stepSize * doorClearancePenaltyWeight * 1.5f * blockRatio;
                }
            }

            // Small symmetry penalty when between two neighboring cars to guide the trajectory along the bay centerline
            if (leftClearance < 3.5f && rightClearance < 3.5f)
            {
                float diff = Mathf.Abs(rightClearance - leftClearance);
                float symRatio = Mathf.Clamp01(diff / targetClearance);
                penalty += stepSize * 0.25f * doorClearancePenaltyWeight * symRatio;
            }

            return penalty;
        }

        private static bool TryGetCarColliderFootprint(
            Collider col,
            out Vector3 worldCenter,
            out Vector3 forwardAxis,
            out Vector3 rightAxis,
            out float halfWidth,
            out float halfLength)
        {
            if (col is BoxCollider box)
            {
                Transform t = box.transform;
                Vector3 lossy = t.lossyScale;
                float sx = Mathf.Abs(box.size.x * lossy.x);
                float sz = Mathf.Abs(box.size.z * lossy.z);
                if (sx < 0.8f || sz < 2.0f)
                {
                    worldCenter = Vector3.zero;
                    forwardAxis = Vector3.forward;
                    rightAxis = Vector3.right;
                    halfWidth = 0f;
                    halfLength = 0f;
                    return false;
                }

                worldCenter = t.TransformPoint(box.center);
                forwardAxis = Vector3.ProjectOnPlane(t.forward, Vector3.up).normalized;
                if (forwardAxis.sqrMagnitude < 1e-4f)
                {
                    forwardAxis = Vector3.forward;
                }
                rightAxis = Vector3.Cross(Vector3.up, forwardAxis).normalized;
                halfWidth = sx * 0.5f;
                halfLength = sz * 0.5f;
                return true;
            }

            Bounds b = col.bounds;
            if (b.size.x < 0.8f && b.size.z < 0.8f)
            {
                worldCenter = Vector3.zero;
                forwardAxis = Vector3.forward;
                rightAxis = Vector3.right;
                halfWidth = 0f;
                halfLength = 0f;
                return false;
            }

            worldCenter = b.center;
            forwardAxis = Vector3.ProjectOnPlane(col.transform.forward, Vector3.up).normalized;
            if (forwardAxis.sqrMagnitude < 1e-4f)
            {
                forwardAxis = Vector3.forward;
            }
            rightAxis = Vector3.Cross(Vector3.up, forwardAxis).normalized;
            halfWidth = Mathf.Min(b.extents.x, b.extents.z);
            halfLength = Mathf.Max(b.extents.x, b.extents.z);
            return true;
        }

        private bool IsCollision(Vector3 carBasePos, float yawDeg)
        {
            Quaternion rot = Quaternion.Euler(0f, yawDeg, 0f);
            Vector3 boxCenter = carBasePos + rot * new Vector3(bodyCenterLocalOffset.x, Mathf.Max(0.65f, bodyCenterLocalOffset.y), bodyCenterLocalOffset.z);
            Vector3 halfExtents = new Vector3(
                (carWidth * 0.5f) + safetyMargin,
                0.45f,
                (carLength * 0.5f) + safetyMargin
            );

            int hitCount = Physics.OverlapBoxNonAlloc(
                boxCenter,
                halfExtents,
                overlapBuffer,
                rot,
                ~0,
                QueryTriggerInteraction.Ignore
            );

            int obstaclesLayer = LayerMask.NameToLayer("Obstacles");
            float roadTopLimitY = carBasePos.y + groundClearanceHeight;

            for (int i = 0; i < hitCount; i++)
            {
                Collider col = overlapBuffer[i];
                if (col == null || col.isTrigger)
                {
                    continue;
                }

                // Ignore ego vehicle's own colliders
                if (col.transform.IsChildOf(transform))
                {
                    continue;
                }

                // Ignore target parking zone and ground plane
                if (col.CompareTag("Finish") || col.gameObject.name == "Plane")
                {
                    continue;
                }

                // Ignore flat road surface colliders whose top surface lies at or below wheel ground clearance
                if (col.bounds.max.y <= roadTopLimitY)
                {
                    continue;
                }

                bool isObstacleCar = col.CompareTag("Car") ||
                                     (col.transform.parent != null && col.transform.parent.CompareTag("Car"));
                bool isWall = col.CompareTag("Wall");
                bool isRaisedKerb = string.Equals(col.gameObject.tag, "Kerb", System.StringComparison.Ordinal) && col.bounds.max.y > roadTopLimitY;
                bool isObstacleLayer = obstaclesLayer >= 0 && col.gameObject.layer == obstaclesLayer;

                if (isObstacleCar || isWall || isRaisedKerb || isObstacleLayer)
                {
                    return true;
                }
            }

            return false;
        }

        private void ReconstructWaypoints(SearchNode goalNode, float groundY, Vector3 exactGoalPos, Quaternion exactGoalRot, bool appendExactGoal)
        {
            currentPath.Clear();
            SearchNode curr = goalNode;
            while (curr != null)
            {
                Vector3 pos = new Vector3(curr.x, groundY, curr.z);
                Quaternion rot = Quaternion.Euler(0f, curr.yaw, 0f);
                currentPath.Add(new HybridPathWaypoint(pos, rot, curr.yaw, curr.isReverse, curr.steerAngle));
                curr = curr.parent;
            }

            currentPath.Reverse();

            // Propagate initial movement direction and steering angle onto the start pose (index 0)
            // so the initial car pose in the Editor reflects the first maneuver's gear and wheel angle.
            if (currentPath.Count > 1)
            {
                HybridPathWaypoint startWp = currentPath[0];
                startWp.isReverse = currentPath[1].isReverse;
                startWp.steeringAngle = currentPath[1].steeringAngle;
                currentPath[0] = startWp;
            }

            if (appendExactGoal && currentPath.Count > 0)
            {
                HybridPathWaypoint lastWp = currentPath[currentPath.Count - 1];
                Vector3 alignedGoalPos = new Vector3(exactGoalPos.x, groundY, exactGoalPos.z);
                float distToExactGoal = Vector2.Distance(
                    new Vector2(lastWp.position.x, lastWp.position.z),
                    new Vector2(alignedGoalPos.x, alignedGoalPos.z)
                );

                float finalGoalYaw = NormalizeAngle360(exactGoalRot.eulerAngles.y);
                if (allowBidirectionalGoalHeading)
                {
                    float diff0 = Mathf.Abs(Mathf.DeltaAngle(lastWp.yaw, finalGoalYaw));
                    float diff180 = Mathf.Abs(Mathf.DeltaAngle(lastWp.yaw, finalGoalYaw + 180f));
                    if (diff180 < diff0)
                    {
                        finalGoalYaw = NormalizeAngle360(finalGoalYaw + 180f);
                    }
                }

                if (distToExactGoal > 0.15f)
                {
                    Vector3 toGoal = alignedGoalPos - lastWp.position;
                    Vector3 lastFwd = lastWp.rotation * Vector3.forward;
                    bool finalSegmentReverse = Vector3.Dot(toGoal, lastFwd) < 0f;

                    currentPath.Add(new HybridPathWaypoint(
                        alignedGoalPos,
                        Quaternion.Euler(0f, finalGoalYaw, 0f),
                        finalGoalYaw,
                        finalSegmentReverse,
                        0f
                    ));
                }
            }
        }

        private static float NormalizeAngle360(float angleDeg)
        {
            float a = angleDeg % 360f;
            if (a < 0f)
            {
                a += 360f;
            }
            return a;
        }

        private static long PackGridKey(int gx, int gz, int gyaw, bool isReverse)
        {
            long xPart = (gx & 0xFFFFL) << 32;
            long zPart = (gz & 0xFFFFL) << 16;
            long yawPart = (gyaw & 0x7FFFL) << 1;
            long revPart = isReverse ? 1L : 0L;
            return xPart | zPart | yawPart | revPart;
        }

#if UNITY_EDITOR
        private void OnDrawGizmos()
        {
            CarAgent agent90 = GetComponent<CarAgent>();
            if (agent90 != null && (!agent90.useHybridAStar || !agent90.visualizeHybridAStarPath))
            {
                return;
            }
            CarAgentParallel agentParallel = GetComponent<CarAgentParallel>();
            if (agentParallel != null && (!agentParallel.useHybridAStar || !agentParallel.visualizeHybridAStarPath))
            {
                return;
            }

            if (!visualizePathInEditor || currentPath == null || currentPath.Count == 0)
            {
                return;
            }

            Matrix4x4 prevMatrix = Gizmos.matrix;
            Color prevColor = Gizmos.color;

            int count = currentPath.Count;
            int stepInterval = Mathf.Max(1, poseVisualizationInterval);

            // 1. Draw trajectory path segments colored by Forward vs. Reverse
            for (int i = 0; i < count; i++)
            {
                HybridPathWaypoint wp = currentPath[i];
                Color dirLineColor = wp.isReverse ? reversePathColor : forwardPathColor;

                if (i < count - 1)
                {
                    HybridPathWaypoint nextWp = currentPath[i + 1];
                    Gizmos.color = nextWp.isReverse ? reversePathColor : forwardPathColor;
                    Vector3 p0 = wp.position + Vector3.up * 0.12f;
                    Vector3 p1 = nextWp.position + Vector3.up * 0.12f;
                    Gizmos.DrawLine(p0, p1);
                }

                // Draw waypoint center marker
                bool isActiveTarget = (i == currentWaypointIndex);
                Gizmos.color = isActiveTarget ? activeWaypointColor : dirLineColor;
                Gizmos.DrawSphere(wp.position + Vector3.up * 0.12f, isActiveTarget ? 0.18f : 0.08f);

                // Draw car pose and 4 wheel positions at intervals (and always for start, active target, cusp points, and final pose)
                bool isCusp = (i > 0 && i < count - 1 && currentPath[i].isReverse != currentPath[i + 1].isReverse);
                bool shouldDrawPose = (i == 0) || (i == count - 1) || isActiveTarget || isCusp || (i % stepInterval == 0);

                if (shouldDrawPose)
                {
                    if (visualizeCarPoses)
                    {
                        DrawCarBodyPoseGizmo(wp, isActiveTarget);
                    }
                    if (visualizeWheelPositions)
                    {
                        DrawFourWheelsGizmo(wp);
                    }
                    if (visualizeDoorClearanceZones && i == count - 1)
                    {
                        DrawDoorClearanceWingsGizmo(wp);
                    }
                }
            }

            // 2. Draw guiding line from ego vehicle's current position to the active guiding waypoint
            if (currentWaypointIndex >= 0 && currentWaypointIndex < count)
            {
                Gizmos.matrix = Matrix4x4.identity;
                Gizmos.color = activeWaypointColor;
                Vector3 egoAnchor = transform.position + Vector3.up * 0.25f;
                Vector3 targetAnchor = currentPath[currentWaypointIndex].position + Vector3.up * 0.18f;
                Gizmos.DrawLine(egoAnchor, targetAnchor);
            }

            Gizmos.matrix = prevMatrix;
            Gizmos.color = prevColor;
        }

        private void DrawCarBodyPoseGizmo(HybridPathWaypoint wp, bool isActiveTarget)
        {
            Color bodyColor = wp.isReverse ? reverseCarBodyColor : forwardCarBodyColor;
            if (isActiveTarget)
            {
                bodyColor = Color.Lerp(bodyColor, activeWaypointColor, 0.45f);
                bodyColor.a = 0.85f;
            }

            Gizmos.color = bodyColor;
            Gizmos.matrix = Matrix4x4.TRS(wp.position, wp.rotation, Vector3.one);

            // Draw vehicle footprint chassis box and lower skirt
            Vector3 chassisCenter = new Vector3(bodyCenterLocalOffset.x, 0.55f, bodyCenterLocalOffset.z);
            Vector3 chassisSize = new Vector3(carWidth, 0.75f, carLength);
            Gizmos.DrawWireCube(chassisCenter, chassisSize);

            // Draw directional arrow on the car hood/roof indicating forward (+Z) or reverse (-Z) motion
            float dirSign = wp.isReverse ? -1f : 1f;
            Vector3 arrowStart = new Vector3(0f, 0.96f, bodyCenterLocalOffset.z - dirSign * (carLength * 0.25f));
            Vector3 arrowTip = new Vector3(0f, 0.96f, bodyCenterLocalOffset.z + dirSign * (carLength * 0.35f));
            Vector3 arrowLeft = arrowTip - new Vector3(0.28f, 0f, dirSign * 0.42f);
            Vector3 arrowRight = arrowTip - new Vector3(-0.28f, 0f, dirSign * 0.42f);

            Gizmos.DrawLine(arrowStart, arrowTip);
            Gizmos.DrawLine(arrowTip, arrowLeft);
            Gizmos.DrawLine(arrowTip, arrowRight);
        }

        private void DrawDoorClearanceWingsGizmo(HybridPathWaypoint wp)
        {
            float doorSpanZ = Mathf.Min(1.75f, carLength * 0.45f);
            float wingWidth = Mathf.Max(0.25f, comfortableDoorOpenClearance);
            float halfCarW = carWidth * 0.5f;

            Gizmos.matrix = Matrix4x4.TRS(wp.position, wp.rotation, Vector3.one);
            Gizmos.color = new Color(0.15f, 0.85f, 1.0f, 0.55f);

            Vector3 leftDoorZoneCenter = new Vector3(bodyCenterLocalOffset.x - halfCarW - wingWidth * 0.5f, 0.55f, bodyCenterLocalOffset.z + 0.1f);
            Vector3 rightDoorZoneCenter = new Vector3(bodyCenterLocalOffset.x + halfCarW + wingWidth * 0.5f, 0.55f, bodyCenterLocalOffset.z + 0.1f);
            Vector3 doorZoneSize = new Vector3(wingWidth, 0.65f, doorSpanZ);

            Gizmos.DrawWireCube(leftDoorZoneCenter, doorZoneSize);
            Gizmos.DrawWireCube(rightDoorZoneCenter, doorZoneSize);
        }

        private void DrawFourWheelsGizmo(HybridPathWaypoint wp)
        {
            Color wheelColor = wp.isReverse ? reverseWheelColor : forwardWheelColor;
            Gizmos.color = wheelColor;

            // Draw front and rear axle lines connecting left & right wheel hubs
            Gizmos.matrix = Matrix4x4.TRS(wp.position, wp.rotation, Vector3.one);
            Gizmos.DrawLine(wheelLocalOffsets[0], wheelLocalOffsets[1]); // Front axle
            Gizmos.DrawLine(wheelLocalOffsets[2], wheelLocalOffsets[3]); // Rear axle

            // Draw all 4 wheels: [0] Front_Right, [1] Front_Left, [2] Rear_Right, [3] Rear_Left
            for (int w = 0; w < 4; w++)
            {
                bool isFrontWheel = (w == 0 || w == 1);
                float wheelSteerDeg = isFrontWheel ? wp.steeringAngle : 0f;

                Vector3 wheelWorldPos = wp.position + (wp.rotation * wheelLocalOffsets[w]);
                Quaternion wheelWorldRot = wp.rotation * Quaternion.Euler(0f, wheelSteerDeg, 0f);

                Gizmos.matrix = Matrix4x4.TRS(wheelWorldPos, wheelWorldRot, Vector3.one);

                // 1. 3D tire bounding wireframe
                float diameter = wheelRadius * 2f;
                Gizmos.DrawWireCube(Vector3.zero, new Vector3(wheelWidth, diameter, diameter));

                // 2. 12-segment circular wheel rim in the wheel's local Y-Z rolling plane
                const int rimSegments = 12;
                Vector3 prevPoint = new Vector3(0f, 0f, wheelRadius);
                for (int s = 1; s <= rimSegments; s++)
                {
                    float angleRad = (s * 2f * Mathf.PI) / rimSegments;
                    Vector3 nextPoint = new Vector3(
                        0f,
                        Mathf.Sin(angleRad) * wheelRadius,
                        Mathf.Cos(angleRad) * wheelRadius
                    );
                    Gizmos.DrawLine(prevPoint, nextPoint);
                    prevPoint = nextPoint;
                }
            }
        }
#endif
    }
}
