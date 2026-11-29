import { enableScreens } from 'react-native-screens';
enableScreens(false);
import { getPixelData } from 'react-native-pixel-data';
import React, { useState } from 'react';
import {
  View, Text, Button, Image, StyleSheet, Alert, ActivityIndicator,
} from 'react-native';
import * as ImagePicker from 'expo-image-picker';
import { loadTensorflowModel } from 'react-native-fast-tflite';
// If you use the hook instead: import { useTensorflowModel } from 'react-native-fast-tflite';

// 1. Load the model once (outside component or in a hook)
let model: any = null;

async function getModel() {
  if (!model) {
    model = await loadTensorflowModel(
      require('../mobile/assets/models/TwoLayerCNN_malaria.tflite'),[]
    );
  }
  return model;
}

export default function MalariaScreen() {
  const [imageUri, setImageUri] = useState<string | null>(null);
  const [result, setResult] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  // 2. Pick an image from the gallery
  const pickImage = async () => {
    const permission = await ImagePicker.requestMediaLibraryPermissionsAsync();
    if (!permission.granted) {
      Alert.alert('Permission needed', 'Allow access to photos to pick an image.');
      return;
    }

    const pickerResult = await ImagePicker.launchImageLibraryAsync({
      mediaTypes: ['images'],
      allowsEditing: true,
      quality: 1,
    });

    if (!pickerResult.canceled) {
      setImageUri(pickerResult.assets[0].uri);
      setResult(null);
    }
  };

  // 3. Run inference
  const predict = async () => {
    if (!imageUri) return;
    setLoading(true);

    try {
      const tfliteModel = await getModel();


const pixelData = await getPixelData({
  source: { type: 'url', value: imageUri },
  resize: { width: 64, height: 64, strategy: 'cover' },
  colorFormat: 'RGB',
  normalization: { preset: 'tensorflow' }, // (pixel - 127.5) / 127.5
  dataLayout: 'NCHW', // your model expects [1, 3, 64, 64]
  outputFormat: 'float32Array',
});

// Assuming getPixelData returns { pixels: Float32Array } or similar
// Check your library's actual return shape with console.log(pixelData)
const float32Data = new Float32Array(pixelData.data);
// Extract the ArrayBuffer, handling potential byteOffset
const inputBuffer = float32Data.buffer.slice(
  float32Data.byteOffset,
  float32Data.byteOffset + float32Data.byteLength
);

const outputs = tfliteModel.runSync([inputBuffer]);
const probs = new Float32Array(outputs[0]);
const label = probs[0] > probs[1] ? 'Parasitized' : 'Uninfected';
setResult(`${label} (${(Math.max(probs[0], probs[1]) * 100).toFixed(1)}%)`);

      Alert.alert(
        'Model Loaded',
        `Input tensors: ${tfliteModel.inputs.length}\n` +
        `Output tensors: ${tfliteModel.outputs.length}\n\n` +
        'Preprocessing not yet wired. Add image-to-tensor conversion next.'
      );

      // Example of running the model once you have `inputBuffer`:
      // const outputs = tfliteModel.runSync([inputBuffer]);
      // const probs = new Float32Array(outputs[0]);
      // const label = probs[0] > probs[1] ? 'Parasitized' : 'Uninfected';
      // setResult(`${label} (${(Math.max(...probs) * 100).toFixed(1)}%)`);

    } catch (e: any) {
      Alert.alert('Error', e.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <View style={styles.container}>
      <Text style={styles.title}>Malaria Screening</Text>

      <Button title="Pick an Image" onPress={pickImage} />

      {imageUri && (
        <Image source={{ uri: imageUri }} style={styles.preview} />
      )}

      <Button
        title="Predict"
        onPress={predict}
        disabled={!imageUri || loading}
      />

      {loading && <ActivityIndicator size="large" />}

      {result && <Text style={styles.result}>{result}</Text>}
    </View>
  );
}

const styles = StyleSheet.create({
  container: { flex: 1, alignItems: 'center', justifyContent: 'center', padding: 20 },
  title: { fontSize: 22, fontWeight: 'bold', marginBottom: 20 },
  preview: { width: 200, height: 200, marginVertical: 20, borderRadius: 8 },
  result: { fontSize: 18, marginTop: 20, fontWeight: '600' },
});