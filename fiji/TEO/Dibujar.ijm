// Pinta cada seccion de la tabla como una elipse, en una imagen del mismo tamano que la original: para comparar lo medido con lo real.
#@ File (label="Carpeta de imagenes", style="directory") entrada
#@ File (label="secciones.csv (de Medir)") tabla
#@ File (label="Guardar en", style="directory") salida
#@ String (label="Columna que da el color", value="seccion") valor

if (File.getName(entrada) == File.getName(salida) && File.getParent(entrada) == File.getParent(salida)) exit("Guarda en otra carpeta: aqui pisarias los originales.");
setBatchMode(true);
R = split(replace(File.openAsString(tabla), "\r", ""), "\n");
C = split(R[0], ",");
N = newArray("imagen", "t", "z", "x", "y", "A", "B", "angulo", valor);
K = newArray(N.length);
for (k = 0; k < N.length; k++) {
	K[k] = -1;
	for (c = 0; c < C.length; c++) if (C[c] == N[k]) K[k] = c;
	if (K[k] < 0) exit("La tabla no tiene la columna " + N[k]);
}
F = Array.sort(getFileList(entrada));
File.makeDirectory(salida);
hechas = 0;
for (i = 0; i < F.length; i++) {
	m = toLowerCase(F[i]);
	if ((!endsWith(m, ".tif") && !endsWith(m, ".tiff")) || startsWith(m, "proyeccion_")) continue;
	nombre = File.getNameWithoutExtension(F[i]);
	id = 0;
	for (r = 1; r < R.length; r++) {
		P = split(R[r], ",");
		if (P.length < C.length || P[K[0]] != nombre) continue;
		if (id == 0) {
			open(entrada + "/" + F[i]);
			Stack.getDimensions(w, h, nc, nz, nt);
			getVoxelSize(dx, dy, dz, unidad);
			close();
			newImage(nombre, "16-bit black", w, h, nz * nt);
			if (nt > 1) run("Stack to Hyperstack...", "order=xyczt(default) channels=1 slices=" + nz + " frames=" + nt + " display=Grayscale");
			setVoxelSize(dx, dy, dz, unidad);
			id = getImageID();
		}
		t = parseFloat(P[K[1]]); z = parseFloat(P[K[2]]);
		if (t >= nt || z >= nz) exit(F[i] + ": la tabla tiene planos o tiempos que la imagen no tiene");
		if (nt > 1) Stack.setPosition(1, z + 1, t + 1); else setSlice(z + 1);
		elipse(parseFloat(P[K[3]]), parseFloat(P[K[4]]), parseFloat(P[K[5]]), parseFloat(P[K[6]]), parseFloat(P[K[7]]) * PI / 180, minOf(65535, maxOf(0, round(parseFloat(P[K[8]])))));
	}
	if (id == 0) { print("Sin objetos en la tabla: " + F[i]); continue; }
	saveAs("Tiff", salida + "/" + nombre + ".tif");
	close();
	hechas++;
	showProgress(i, F.length);
}
print("Hecho. Dibujar: " + hechas + " imagenes");

function elipse(cx, cy, A, B, angulo, v) {
	c = cos(angulo); n = sin(angulo); r = A / 2;
	x1 = minOf(getWidth() - 1, Math.ceil(cx + r)); y1 = minOf(getHeight() - 1, Math.ceil(cy + r));
	for (y = maxOf(0, floor(cy - r)); y <= y1; y++) for (x = maxOf(0, floor(cx - r)); x <= x1; x++) {
		a = 2 * ((x - cx) * c + (y - cy) * n) / A; b = 2 * ((y - cy) * c - (x - cx) * n) / B;
		if (a * a + b * b <= 1) setPixel(x, y, v);
	}
}
