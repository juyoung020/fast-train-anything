[Setup]
AppName=JSBSim
AppVersion=1.3.0
AppPublisherURL=https://github.com/JSBSim-Team/jsbsim
DefaultDirName={localappdata}\JSBSim
OutputBaseFilename=JSBSim-1.3.0--setup
AlwaysShowDirOnReadyPage=yes
LicenseFile=C:/Users/user one/Desktop/training-fast-anything/work/jsbsim-1.3.0\COPYING
WizardStyle=modern
WizardImageStretch=no
WizardImageFile=logos\*.bmp
WizardSmallImageFile=small\*.bmp

[Components]
Name: "JSBSim"; Description: "JSBSim executable"; Types: full compact
Name: "data"; Description: "JSBSim aircraft data and example scripts"; Types: full
Name: "aeromatic"; Description: "Aeromatic++ executable"; Types: full compact
Name: "aeromatic/samples"; Description: "Aeromatic++ samples"; Types: full
Name: "devfiles"; Description: "JSBSim development files (headers and C++ library)"; Types: full
Name: "devfiles\matlab"; Description: "Files to build a JSBSim S-Function for Matlab"; Types: full

[Files]
Source: "C:/Users/user one/Desktop/training-fast-anything/evals/projects/jsbsim_f16_multi/build\src\JSBSim.exe"; DestDir: "{app}"; Components: JSBSim
Source: "C:/Users/user one/Desktop/training-fast-anything/work/jsbsim-1.3.0\COPYING"; DestDir: "{app}"; DestName: JSBSim-LICENSE.txt; Components: JSBSim
Source: "C:/Users/user one/Desktop/training-fast-anything/work/jsbsim-1.3.0\src\simgear\xml\COPYING"; DestDir: "{app}"; DestName: libexpat-LICENSE.txt; Components: JSBSim
Source: "C:/Users/user one/Desktop/training-fast-anything/work/jsbsim-1.3.0\src\GeographicLib\LICENSE.txt"; DestDir: "{app}"; DestName: GeographicLib-LICENSE.txt; Components: JSBSim
Source: "C:/Users/user one/Desktop/training-fast-anything/evals/projects/jsbsim_f16_multi/build\utils\aeromatic++\aeromatic.exe"; DestDir: "{app}\aeromatic++"; Components: aeromatic
Source: "C:/Users/user one/Desktop/training-fast-anything/evals/projects/jsbsim_f16_multi/build\msvcp*.dll"; DestDir: "{app}"; Components: JSBSim aeromatic
Source: "C:/Users/user one/Desktop/training-fast-anything/work/jsbsim-1.3.0\aircraft\*.xml"; DestDir: "{app}\aircraft"; Flags: recursesubdirs; Components: data
Source: "C:/Users/user one/Desktop/training-fast-anything/work/jsbsim-1.3.0\data_output\*.xml"; DestDir: "{app}\data_output"; Components: data
Source: "C:/Users/user one/Desktop/training-fast-anything/work/jsbsim-1.3.0\engine\*.xml"; DestDir: "{app}\engine"; Components: data
Source: "C:/Users/user one/Desktop/training-fast-anything/work/jsbsim-1.3.0\scripts\*.xml"; DestDir: "{app}\scripts"; Components: data
Source: "C:/Users/user one/Desktop/training-fast-anything/work/jsbsim-1.3.0\systems\*.xml"; DestDir: "{app}\systems"; Components: data
Source: "C:/Users/user one/Desktop/training-fast-anything/work/jsbsim-1.3.0\utils\aeromatic++\samples\*.param"; DestDir: "{app}\aeromatic++\samples"; Components: aeromatic/samples
Source: "C:/Users/user one/Desktop/training-fast-anything/evals/projects/jsbsim_f16_multi/build\src\JSBSim.lib"; DestDir: "{app}\lib"; Components: devfiles
Source: "C:/Users/user one/Desktop/training-fast-anything/work/jsbsim-1.3.0\src\*.h"; DestDir: "{app}\include"; Flags: recursesubdirs; Components: devfiles
Source: "C:/Users/user one/Desktop/training-fast-anything/work/jsbsim-1.3.0\src\*.hxx"; DestDir: "{app}\include"; Flags: recursesubdirs; Components: devfiles
Source: "C:/Users/user one/Desktop/training-fast-anything/work/jsbsim-1.3.0\matlab\*.cpp"; DestDir: "{app}\matlab"; Components: devfiles\matlab
Source: "C:/Users/user one/Desktop/training-fast-anything/work/jsbsim-1.3.0\matlab\*.h"; DestDir: "{app}\matlab"; Components: devfiles\matlab
Source: "C:/Users/user one/Desktop/training-fast-anything/evals/projects/jsbsim_f16_multi/build\matlab\JSBSimSimulinkCompile.m"; DestDir: "{app}\matlab"; Components: devfiles\matlab
Source: "C:/Users/user one/Desktop/training-fast-anything/work/jsbsim-1.3.0\matlab\TestJSBSim.m"; DestDir: "{app}\matlab"; Components: devfiles\matlab
Source: "C:/Users/user one/Desktop/training-fast-anything/work/jsbsim-1.3.0\matlab\ex737cruise.slx"; DestDir: "{app}\matlab"; Components: devfiles\matlab
Source: "C:/Users/user one/Desktop/training-fast-anything/work/jsbsim-1.3.0\matlab\README.md"; DestDir: "{app}\matlab"; Components: devfiles\matlab
Source: "C:/Users/user one/Desktop/training-fast-anything/work/jsbsim-1.3.0\matlab\LICENSE.txt"; DestDir: "{app}\matlab"; Components: devfiles\matlab
