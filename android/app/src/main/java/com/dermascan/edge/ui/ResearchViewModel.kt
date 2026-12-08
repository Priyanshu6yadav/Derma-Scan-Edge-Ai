package com.dermascan.edge.ui

import android.app.Application
import android.graphics.Bitmap
import android.net.Uri
import android.os.SystemClock
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.dermascan.edge.data.ImageDecoder
import com.dermascan.edge.domain.*
import com.dermascan.edge.inference.*
import com.dermascan.edge.preprocessing.FrozenPreprocessing
import com.dermascan.edge.quality.FrozenQuality
import kotlinx.coroutines.*
import kotlinx.coroutines.flow.*
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock

data class UiState(val loading: Boolean = true, val ready: Boolean = false, val status: String = "Verifying local model…",
                   val error: String? = null, val preview: Bitmap? = null, val result: ResearchResult? = null,
                   val config: DeploymentConfig? = null)
class ResearchViewModel(application: Application) : AndroidViewModel(application) {
    private val _state = MutableStateFlow(UiState())
    val state = _state.asStateFlow()
    private val mutex = Mutex()
    private var engine: OfflineEngine? = null
    private var closed = false
    init {
        viewModelScope.launch {
            try {
                val ready = withContext(Dispatchers.IO) { mutex.withLock {
                    check(!closed)
                    OfflineEngine(application.assets).also { engine = it }
                } }
                _state.value = UiState(loading = false, ready = true, status = "Offline model verified · CPU", config = ready.config)
            } catch (failure: Exception) {
                if (failure is CancellationException) throw failure
                _state.value = UiState(loading = false, error = failure.message ?: "Model initialization failed", status = "Model unavailable")
            }
        }
    }
    fun analyse(uri: Uri) {
        if (_state.value.loading || !_state.value.ready) return
        _state.update { it.copy(loading = true, preview = null, result = null, error = null, status = "Analysing locally…") }
        viewModelScope.launch {
            var decoded: ImageDecoder.Decoded? = null
            try {
                val result = withContext(Dispatchers.Default) { mutex.withLock {
                    val session = checkNotNull(engine)
                    val config = session.config
                    val start = SystemClock.elapsedRealtimeNanos()
                    try {
                        decoded = ImageDecoder.decode(getApplication<Application>().contentResolver, uri)
                    } finally {
                        if (uri.authority == getApplication<Application>().packageName + ".files")
                            getApplication<Application>().cacheDir.resolve("captures").listFiles()?.forEach { it.delete() }
                    }
                    val decodeEnd = SystemClock.elapsedRealtimeNanos()
                    val tensor = FrozenPreprocessing.tensor(decoded!!.rgb, config)
                    val preEnd = SystemClock.elapsedRealtimeNanos()
                    val quality = FrozenQuality.measure(decoded!!.rgb)
                    val qualityEnd = SystemClock.elapsedRealtimeNanos()
                    val logits = session.predict(tensor)
                    val inferEnd = SystemClock.elapsedRealtimeNanos()
                    val scores = Postprocessing.scores(logits, config.malignantClassIds, config.temperature)
                    val outcome = Postprocessing.outcome(scores.malignancy, quality.accepted(config), config.threshold)
                    val end = SystemClock.elapsedRealtimeNanos()
                    fun ms(a: Long, b: Long) = (b-a)/1e6
                    ResearchResult(scores, quality, outcome,
                        Timings(ms(start,decodeEnd),ms(decodeEnd,preEnd),ms(preEnd,qualityEnd),ms(qualityEnd,inferEnd),ms(inferEnd,end),ms(start,end)),config.version)
                } }
                _state.update { it.copy(loading = false, preview = decoded?.bitmap, result = result, status = "Research assessment complete") }
            } catch (failure: Exception) {
                decoded?.bitmap?.recycle()
                if (failure is CancellationException) throw failure
                _state.update { it.copy(loading = false, error = failure.message ?: "Assessment failed", status = "Unresolved") }
            }
        }
    }
    fun reset() { _state.update { it.copy(preview = null, result = null, error = null, status = "Offline model verified · CPU") } }
    override fun onCleared() {
        // Finish any native call before releasing the session; never close while run() is active.
        CoroutineScope(Dispatchers.IO).launch { mutex.withLock { closed = true; engine?.close(); engine = null } }
        super.onCleared()
    }
}
