// 메뉴 한 번으로 데모 장면을 만들고 녹화한다: 위쪽 메뉴 HomeWorkout
//  1. 장면 만들기      : results/unity 폴더를 찾아서(못 찾으면 고르게 함) 장면을 만들고 저장
//  2. 데모 MP4 녹화    : Game 창을 1920x1080으로 맞추고 ▶ 재생하면서 프레임마다 찍어 results/demo_unity.mp4로 저장
//  3. 녹화 파일 위치 열기
using System.IO;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

public static class HomeWorkoutSetupMenu
{
    const string SceneFolder = "Assets/HomeWorkout";
    const string ScenePath = "Assets/HomeWorkout/HomeWorkout_Demo.unity";
    const string PrefKey = "HomeWorkout_DataDir";

    [MenuItem("HomeWorkout/1. 장면 만들기", false, 1)]
    static void MakeSceneMenu()
    {
        if (!EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo()) return;
        MakeScene();
    }

    static bool MakeScene()
    {
        string dir = FindDataDir();
        if (dir == null)
        {
            dir = EditorUtility.OpenFolderPanel("p10_unity_export.py가 만든 results/unity 폴더를 골라 줘", "", "");
            if (string.IsNullOrEmpty(dir)) return false;
            if (!File.Exists(Path.Combine(dir, "clips.csv")))
            {
                EditorUtility.DisplayDialog("HomeWorkout",
                    "그 폴더에 clips.csv가 없어.\n파이썬에서 python scripts/p10_unity_export.py 를 먼저 돌려 줘.", "확인");
                return false;
            }
        }
        dir = Path.GetFullPath(dir).Replace('\\', '/');
        EditorPrefs.SetString(PrefKey, dir);

        var scene = EditorSceneManager.NewScene(NewSceneSetup.DefaultGameObjects, NewSceneMode.Single);
        var go = new GameObject("HomeWorkoutViewer");
        var viewer = go.AddComponent<HomeWorkoutViewer>();
        viewer.dataDir = dir;
        EditorUtility.SetDirty(viewer);
        if (!AssetDatabase.IsValidFolder(SceneFolder)) AssetDatabase.CreateFolder("Assets", "HomeWorkout");
        EditorSceneManager.SaveScene(scene, ScenePath);
        Selection.activeGameObject = go;
        HomeWorkoutViewer.TrySetGameViewSize(HomeWorkoutViewer.OutW, HomeWorkoutViewer.OutH);
        Debug.Log("[HomeWorkout] 장면 저장: " + ScenePath + " / 데이터: " + dir + "  → 위쪽 ▶ 버튼을 누르면 재생돼");
        return true;
    }

    [MenuItem("HomeWorkout/2. 데모 MP4 녹화", false, 2)]
    static void RecordMenu()
    {
        if (EditorApplication.isPlaying)
        {
            EditorUtility.DisplayDialog("HomeWorkout", "재생(▶)을 먼저 멈추고 다시 눌러 줘.", "확인");
            return;
        }
        if (Object.FindFirstObjectByType<HomeWorkoutViewer>() == null)
        {
            if (!EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo()) return;
            if (File.Exists(ScenePath)) EditorSceneManager.OpenScene(ScenePath);
            else if (!MakeScene()) return;
        }
        if (Object.FindFirstObjectByType<HomeWorkoutViewer>() == null)
        {
            EditorUtility.DisplayDialog("HomeWorkout", "장면에 HomeWorkoutViewer가 없어. 메뉴 1. 장면 만들기를 먼저 눌러 줘.", "확인");
            return;
        }
        bool sized = HomeWorkoutViewer.TrySetGameViewSize(HomeWorkoutViewer.OutW, HomeWorkoutViewer.OutH);
        if (!sized)
            Debug.LogWarning("[HomeWorkout] Game 창 해상도를 자동으로 못 맞췄어. Game 창 위쪽 해상도 목록에서 1920x1080을 골라 줘.");
        SessionState.SetBool(HomeWorkoutViewer.RecordFlagKey, true);
        EditorApplication.isPlaying = true;
    }

    [MenuItem("HomeWorkout/3. 녹화 파일 위치 열기", false, 3)]
    static void RevealMenu()
    {
        var viewer = Object.FindFirstObjectByType<HomeWorkoutViewer>();
        string dir = viewer != null ? viewer.dataDir : EditorPrefs.GetString(PrefKey, "");
        if (string.IsNullOrEmpty(dir))
        {
            EditorUtility.DisplayDialog("HomeWorkout", "데이터 폴더를 아직 몰라. 메뉴 1. 장면 만들기를 먼저 눌러 줘.", "확인");
            return;
        }
        string path = Path.GetFullPath(Path.Combine(dir, "..", "demo_unity.mp4"));
        EditorUtility.RevealInFinder(File.Exists(path) ? path : Path.GetFullPath(Path.Combine(dir, "..")));
    }

    // 유니티 프로젝트 기준으로 흔한 위치를 찾아본다 (레포의 unity\HomeWorkoutViewer → results\unity,
    // 내 PC의 AI_ML_Unity_Final\HomeWorkoutViewer → AI_ML_Python_Final\final_project\results\unity)
    static string FindDataDir()
    {
        string saved = EditorPrefs.GetString(PrefKey, "");
        string project = Path.GetFullPath(Path.Combine(Application.dataPath, ".."));
        string[] candidates =
        {
            saved,
            Path.Combine(project, "..", "..", "results", "unity"),  // 레포: unity/HomeWorkoutViewer → results/unity
            Path.Combine(project, "..", "..", "AI_ML_Python_Final", "final_project", "results", "unity"),
            Path.Combine(project, "..", "AI_ML_Python_Final", "final_project", "results", "unity"),
            Path.Combine(project, "..", "final_project", "results", "unity"),
            Path.Combine(project, "..", "results", "unity"),
        };
        foreach (string c in candidates)
        {
            if (string.IsNullOrEmpty(c)) continue;
            if (File.Exists(Path.Combine(c, "clips.csv"))) return Path.GetFullPath(c);
        }
        return null;
    }
}
